"""文档加载：支持 PDF / TXT / DOCX / Markdown。"""

from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md", ".markdown"}


def load_document(file_path: str):
    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif suffix in {".txt", ".md", ".markdown"}:
        loader = TextLoader(file_path, encoding="utf-8")
    elif suffix == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"不支持的文件类型：{suffix}")

    return loader.load()
