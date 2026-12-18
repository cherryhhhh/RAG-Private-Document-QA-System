"""问答链路：文档优先，文档不足时自动联网搜索兜底。"""

import os

from .kb_manager import search_kb
from .web_search import search_web

# FAISS 使用归一化向量的 L2 距离：距离越小越相关。
# 1.0 约对应余弦相似度 0.5，超过该阈值的片段视为“不相关”。
DOC_MAX_DISTANCE = float(os.getenv("DOC_MAX_DISTANCE", "1.0"))


def get_llm():
    """延迟导入，未配置 API Key 时由调用方捕获异常。"""
    from langchain_deepseek import ChatDeepSeek

    return ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        temperature=0.2,
        max_retries=2,
    )


def _invoke(prompt_text: str) -> str:
    """直接发送完整提示词，避免用户内容中的花括号被模板引擎误解析。"""
    from langchain_core.messages import HumanMessage

    response = get_llm().invoke([HumanMessage(content=prompt_text)])
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()


def format_doc_hits(doc_hits: list) -> str:
    blocks = []
    for i, (doc, distance) in enumerate(doc_hits, 1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(
            f"[文档片段 {i}] 来源：{source}\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def format_web_results(results: list) -> str:
    blocks = []
    for i, item in enumerate(results, 1):
        text = item.get("content") or item.get("snippet") or ""
        blocks.append(
            f"[网页 {i}] 标题：{item.get('title', '')}\n"
            f"链接：{item.get('url', '')}\n"
            f"内容：{text}"
        )
    return "\n\n".join(blocks)


def judge_sufficiency(question: str, doc_context: str) -> bool:
    """判断文档片段是否足以回答问题，避免“沾边就硬答”。"""
    if not doc_context.strip():
        return False
    verdict = _invoke(
        """你是一个严格的信息充分性检查器。只回答 YES 或 NO。

用户问题：
{question}

可用文档资料：
{context}

判断标准：仅凭上述文档资料，能否给出明确、完整、有依据的回答？
话题相关但没有具体信息时也要回答 NO。
只输出 YES 或 NO，不要解释。
""".replace("{question}", question).replace("{context}", doc_context)
    )
    return verdict.upper().startswith("YES")


def find_relevant_chunks(kb_id: str, embeddings, query: str, top_k: int = 5) -> list:
    """按查询返回知识库中最相关的片段，供上传后浏览。"""
    if not kb_id:
        return []
    return search_kb(kb_id, embeddings, query, k=top_k)


def answer_question(
    kb_id: str,
    embeddings,
    question: str,
    top_k: int = 4,
    enable_web: bool = True,
    max_web_results: int = 5,
) -> dict:
    """完整问答流程。

    返回：
        answer       最终回答
        doc_hits     命中的文档片段 [(Document, distance)]
        web_results  联网搜索结果
        web_backend  实际使用的搜索后端
        web_error    联网搜索错误信息
        used_web     是否使用了联网资料
        sufficient   文档是否足以回答
    """
    hits = search_kb(kb_id, embeddings, question, k=top_k) if kb_id else []
    doc_hits = [(doc, score) for doc, score in hits if score <= DOC_MAX_DISTANCE]
    doc_context = format_doc_hits(doc_hits)
    sufficient = judge_sufficiency(question, doc_context)

    web_results = []
    web_backend = "none"
    web_error = None
    if enable_web and not sufficient:
        search_result = search_web(question, max_results=max_web_results)
        web_results = search_result["results"]
        web_backend = search_result["backend"]
        web_error = search_result["error"]

    web_context = format_web_results(web_results)
    used_web = bool(web_results) and not sufficient

    if not doc_context and not web_context:
        detail = f"（联网搜索状态：{web_error}）" if web_error and enable_web else ""
        return {
            "answer": (
                "知识库中没有找到与该问题相关的资料，联网搜索也没有拿到可用结果，"
                f"因此暂时无法回答。{detail}"
            ),
            "doc_hits": doc_hits,
            "web_results": web_results,
            "web_backend": web_backend,
            "web_error": web_error,
            "used_web": False,
            "sufficient": False,
        }

    doc_section = doc_context or "（无可用文档资料）"
    web_section = web_context or "（无可用网络资料）"
    answer = _invoke(
        """你是一个严谨的问答助手。请综合【文档资料】和【网络资料】回答用户问题。

规则：
1. 优先使用文档资料；文档资料不足时再用网络资料补充。
2. 关键结论后标注来源：文档写 [文档]，网络写 [网页:标题](链接)。
3. 两类资料都没有依据的内容不要写，不要编造。
4. 用简洁中文回答，条理清晰；如果是操作步骤请分点说明。

【文档资料】
{doc_context}

【网络资料】
{web_context}

用户问题：
{question}

回答：
""".replace("{doc_context}", doc_section)
        .replace("{web_context}", web_section)
        .replace("{question}", question)
    )

    return {
        "answer": answer,
        "doc_hits": doc_hits,
        "web_results": web_results,
        "web_backend": web_backend,
        "web_error": web_error,
        "used_web": used_web,
        "sufficient": sufficient,
    }
