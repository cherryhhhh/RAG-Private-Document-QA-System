"""知识库管理：按主题创建多个独立知识库，文档可随时追加。

目录结构：
    data/kbs/registry.json          # 知识库登记表
    data/kbs/<kb_id>/index.faiss    # 单个知识库的向量索引
    data/kbs/<kb_id>/index.pkl      # FAISS 元数据
    data/kbs/<kb_id>/uploads/       # 该知识库的历史上传文件
"""

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

KB_ROOT = Path(os.getenv("KB_ROOT", "data/kbs")).expanduser()
REGISTRY_PATH = KB_ROOT / "registry.json"


def _ensure_root() -> None:
    KB_ROOT.mkdir(parents=True, exist_ok=True)


def _load_registry() -> dict:
    _ensure_root()
    if not REGISTRY_PATH.exists():
        return {"knowledge_bases": []}
    try:
        with REGISTRY_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or "knowledge_bases" not in data:
            return {"knowledge_bases": []}
        return data
    except (json.JSONDecodeError, OSError):
        # 登记表损坏时不要丢掉已有索引，返回空表让用户可以重建
        return {"knowledge_bases": []}


def _save_registry(data: dict) -> None:
    _ensure_root()
    tmp = REGISTRY_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    tmp.replace(REGISTRY_PATH)


def _kb_dir(kb_id: str) -> Path:
    return KB_ROOT / kb_id


def _slugify(name: str) -> str:
    """目录名只保留 ASCII，避开 FAISS 在 Windows 下的中文路径问题；中文名仍用于界面显示。"""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip()).strip("-")
    return (slug or "kb")[:20]


def create_kb(name: str, description: str = "") -> dict:
    """创建一个新的空知识库，返回登记信息。"""
    name = name.strip()
    if not name:
        raise ValueError("知识库名称不能为空")

    registry = _load_registry()
    for kb in registry["knowledge_bases"]:
        if kb["name"] == name:
            raise ValueError(f"知识库“{name}”已存在")

    kb_id = f"{_slugify(name)}-{uuid.uuid4().hex[:6]}"
    (_kb_dir(kb_id) / "uploads").mkdir(parents=True, exist_ok=True)

    kb = {
        "id": kb_id,
        "name": name,
        "description": description.strip(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "files": [],
        "chunk_count": 0,
    }
    registry["knowledge_bases"].append(kb)
    _save_registry(registry)
    return kb


def list_kbs() -> list[dict]:
    registry = _load_registry()
    result = []
    for kb in registry["knowledge_bases"]:
        if (get_index_path(kb["id"]) / "index.faiss").exists():
            item = dict(kb)
            item["ready"] = True
            result.append(item)
        else:
            item = dict(kb)
            item["ready"] = False
            result.append(item)
    return result


def get_kb(kb_id: str) -> dict | None:
    for kb in list_kbs():
        if kb["id"] == kb_id:
            return kb
    return None


def delete_kb(kb_id: str) -> bool:
    """删除知识库登记信息及其索引文件（不影响其他知识库）。"""
    import shutil

    registry = _load_registry()
    before = len(registry["knowledge_bases"])
    registry["knowledge_bases"] = [
        kb for kb in registry["knowledge_bases"] if kb["id"] != kb_id
    ]
    if len(registry["knowledge_bases"]) == before:
        return False
    _save_registry(registry)
    target = _kb_dir(kb_id)
    if target.exists():
        shutil.rmtree(target)
    return True


def get_index_path(kb_id: str) -> Path:
    return _kb_dir(kb_id) / "index"


def get_upload_dir(kb_id: str) -> Path:
    path = _kb_dir(kb_id) / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def add_chunks(kb_id: str, chunks: list, embeddings) -> int:
    """把新切片的向量合并进该知识库已有索引；返回当前总切片数。

    延迟导入 FAISS，避免未安装向量依赖时连知识库管理都无法使用。
    """
    from .vectorstore import build_vectorstore, load_vectorstore, save_vectorstore

    if not chunks:
        kb = get_kb(kb_id)
        return kb["chunk_count"] if kb else 0

    index_path = get_index_path(kb_id)
    # 必须检查索引文件本身，而不是目录：上次保存失败可能留下空目录，
    # 误判为“已有索引”会去读取不存在的 index.faiss。
    if (index_path / "index.faiss").exists():
        store = load_vectorstore(embeddings, str(index_path))
        store.add_documents(chunks)
    else:
        store = build_vectorstore(chunks, embeddings)
    save_vectorstore(store, str(index_path))
    return store.index.ntotal


def update_kb_after_upload(kb_id: str, chunk_count: int, filenames: list[str]) -> dict:
    registry = _load_registry()
    for kb in registry["knowledge_bases"]:
        if kb["id"] == kb_id:
            kb["files"] = list(dict.fromkeys(kb.get("files", []) + filenames))
            kb["chunk_count"] = chunk_count
            kb["updated_at"] = datetime.now().isoformat(timespec="seconds")
            _save_registry(registry)
            return kb
    raise ValueError(f"知识库不存在：{kb_id}")


def search_kb(kb_id: str, embeddings, query: str, k: int = 4) -> list:
    """返回 (Document, distance) 列表；distance 越小越相关。"""
    from .vectorstore import load_vectorstore, search_with_scores

    index_path = get_index_path(kb_id)
    if not (index_path / "index.faiss").exists():
        return []
    store = load_vectorstore(embeddings, str(index_path))
    return search_with_scores(store, query, k=k)
