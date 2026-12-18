import os
from pathlib import Path

from langchain_community.embeddings import HuggingFaceBgeEmbeddings


DEFAULT_MODEL_NAME = "BAAI/bge-base-zh-v1.5"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _check_local_model(model_path: str) -> None:
    path = Path(model_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"BGE_MODEL_PATH 指向的模型目录不存在：{path}")

    if path.is_dir() and not any((path / name).exists() for name in WEIGHT_FILES):
        raise FileNotFoundError(
            "本地 BGE 模型目录缺少权重文件 model.safetensors 或 pytorch_model.bin："
            f"{path}\n"
            "请下载完整的 bge-base-zh-v1.5 模型文件，或删除 BGE_MODEL_PATH 让程序在线加载。"
        )


def get_embedding_model():
    model_name = os.getenv("BGE_MODEL_PATH", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME

    if os.path.exists(os.path.expanduser(model_name)):
        _check_local_model(model_name)

    model_kwargs = {
        "device": os.getenv("BGE_DEVICE", "cpu")
    }

    encode_kwargs = {
        "normalize_embeddings": True
    }

    try:
        return HuggingFaceBgeEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
            query_instruction="为这个句子生成表示以用于检索相关文章："
        )
    except OSError as exc:
        raise RuntimeError(
            "BGE 向量模型加载失败。当前使用的模型为："
            f"{model_name}\n\n"
            "如果你是首次运行，请确保网络可以访问 Hugging Face，并重新运行程序完成模型下载。\n"
            "如果已经下载过，通常是本地缓存不完整导致的。请删除缓存目录后重试：\n"
            r"C:\Users\cherr\.cache\huggingface\hub\models--BAAI--bge-base-zh-v1.5"
            "\n\n也可以手动下载完整模型，然后在 .env 中配置：\n"
            r"BGE_MODEL_PATH=D:\models\bge-base-zh-v1.5"
        ) from exc
