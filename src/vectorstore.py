"""FAISS 向量索引底层操作。每个知识库使用独立目录，互不覆盖。"""

from langchain_community.vectorstores import FAISS


def build_vectorstore(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)


def save_vectorstore(vectorstore, path: str) -> None:
    vectorstore.save_local(path)


def load_vectorstore(embeddings, path: str):
    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True,  # 仅加载本地生成的索引
    )


def search_with_scores(vectorstore, query: str, k: int = 4) -> list:
    """返回 [(Document, distance)]，distance 越小越相似。"""
    return vectorstore.similarity_search_with_score(query, k=k)


def search(vectorstore, query: str, k: int = 4) -> list:
    return vectorstore.similarity_search(query, k=k)
