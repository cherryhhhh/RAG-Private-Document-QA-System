"""FAISS 向量索引底层操作。每个知识库使用独立目录，互不覆盖。"""

import shutil
import tempfile
from pathlib import Path

from langchain_community.vectorstores import FAISS


def _needs_ascii_workaround(path: Path) -> bool:
    """FAISS 的 C++ 层用 fopen 读写文件，Windows 下无法处理非 ASCII 路径。"""
    return any(ord(char) > 127 for char in str(path.resolve()))


def build_vectorstore(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)


def save_vectorstore(vectorstore, path: str) -> None:
    """保存索引：自动创建目录，并绕过中文路径问题。"""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)  # FAISS 不会自己建目录

    if _needs_ascii_workaround(target):
        # 先写到纯 ASCII 的临时目录，再复制回中文路径
        with tempfile.TemporaryDirectory() as tmp:
            vectorstore.save_local(tmp)
            for src in Path(tmp).iterdir():
                shutil.copy2(src, target / src.name)
    else:
        vectorstore.save_local(str(target))


def load_vectorstore(embeddings, path: str):
    """加载索引：绕过中文路径问题；索引文件缺失时给出清晰错误。"""
    source = Path(path)
    for name in ("index.faiss", "index.pkl"):
        if not (source / name).exists():
            raise FileNotFoundError(f"FAISS 索引文件不完整，缺少 {name}：{source / name}")

    if _needs_ascii_workaround(source):
        # 先复制到纯 ASCII 的临时目录，再让 FAISS 读取
        with tempfile.TemporaryDirectory() as tmp:
            for src in source.iterdir():
                shutil.copy2(src, Path(tmp) / src.name)
            return FAISS.load_local(
                tmp, embeddings, allow_dangerous_deserialization=True  # 仅加载本地索引
            )

    return FAISS.load_local(
        str(source), embeddings, allow_dangerous_deserialization=True  # 仅加载本地索引
    )


def search_with_scores(vectorstore, query: str, k: int = 4) -> list:
    """返回 [(Document, distance)]，distance 越小越相似。"""
    return vectorstore.similarity_search_with_score(query, k=k)


def search(vectorstore, query: str, k: int = 4) -> list:
    return vectorstore.similarity_search(query, k=k)
