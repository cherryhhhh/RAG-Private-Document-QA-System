import os

from dotenv import load_dotenv

load_dotenv()  # 先加载 .env，再初始化依赖环境变量的模块

import streamlit as st

from src import kb_manager
from src.embeddings import get_embedding_model
from src.loaders import load_document
from src.rag_chain import answer_question, find_relevant_chunks
from src.splitter import split_documents

st.set_page_config(page_title="RAG 私有文档问答系统", layout="wide")
NO_KB_LABEL = "（不选择，仅联网问答）"
st.title("RAG 私有文档问答系统")
st.caption("按主题建立知识库，随时追加文档；文档里找不到答案时自动联网搜索。")


def show_hits(hits: list) -> None:
    if not hits:
        st.info("没有找到相关片段。")
        return
    for i, (doc, score) in enumerate(hits, 1):
        with st.expander(
            f"片段 {i} · 来源：{doc.metadata.get('source', 'unknown')} · 距离 {float(score):.3f}"
        ):
            st.write(doc.page_content)


def clear_result() -> None:
    st.session_state.pop("last_result", None)


# ---------- 向量模型（只加载一次） ----------
if "embeddings" not in st.session_state:
    try:
        with st.spinner("正在加载 BGE 向量模型，首次运行可能需要下载..."):
            st.session_state.embeddings = get_embedding_model()
    except Exception as exc:
        st.error(f"向量模型加载失败：{exc}")
        st.stop()

embeddings = st.session_state.embeddings
kbs = kb_manager.list_kbs()

# “待切换知识库”必须在 selectbox 实例化之前写入它的 key。
# Streamlit 1.51+ 禁止在 widget 实例化后直接修改同名 session_state key。
if "pending_kb_select" in st.session_state:
    st.session_state["kb_select"] = st.session_state.pop("pending_kb_select")
    st.session_state.pop("last_result", None)

# -------------------------------- 侧边栏 --------------------------------
with st.sidebar:
    st.header("知识库")
    labels = [NO_KB_LABEL] + [kb["name"] for kb in kbs]
    if st.session_state.get("kb_select") not in labels:
        st.session_state["kb_select"] = labels[1] if kbs else NO_KB_LABEL
    chosen = st.selectbox(
        "当前知识库", labels, index=1 if kbs else 0, key="kb_select", on_change=clear_result
    )
    current_kb = next((kb for kb in kbs if kb["name"] == chosen), None)

    if st.session_state.get("kb_notice"):
        st.success(st.session_state.pop("kb_notice"))

    if current_kb:
        st.caption(
            f"文件 {len(current_kb.get('files', []))} 个 · 片段 "
            f"{current_kb.get('chunk_count', 0)} 个"
        )
        if current_kb.get("description"):
            st.caption(current_kb["description"])

    with st.expander("＋ 新建知识库"):
        new_name = st.text_input("主题名称", key="new_kb_name")
        new_desc = st.text_area("用途描述（可选）", key="new_kb_desc", height=70)
        if st.button("创建知识库", key="create_kb"):
            try:
                kb = kb_manager.create_kb(new_name, new_desc)
                st.session_state["pending_kb_select"] = kb["name"]
                st.session_state["kb_notice"] = f"已创建：{kb['name']}"
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if current_kb and st.button("删除当前知识库", key="delete_kb"):
        st.session_state["confirm_delete"] = current_kb["id"]
    if st.session_state.get("confirm_delete") and current_kb:
        if st.session_state["confirm_delete"] == current_kb["id"]:
            st.warning(f"确认删除「{current_kb['name']}」及其全部索引？")
            if st.button("确认删除", key="confirm_delete_btn"):
                deleted_name = current_kb["name"]
                kb_manager.delete_kb(current_kb["id"])
                st.session_state["confirm_delete"] = None
                st.session_state["pending_kb_select"] = NO_KB_LABEL
                st.session_state["kb_notice"] = f"已删除：{deleted_name}"
                st.rerun()

    st.divider()
    st.caption("文档优先 · 联网兜底 · 来源可追溯")

tab_upload, tab_qa = st.tabs(["📥 文档入库", "💬 智能问答"])

# -------------------------------- 文档入库 --------------------------------
with tab_upload:
    if not current_kb:
        st.info("请先在左侧创建或选择一个知识库，再上传文档。")
    else:
        st.subheader(f"向「{current_kb['name']}」添加文档")
        st.caption("每次可上传多个文件，解析结果会追加到当前主题的知识库，不影响其他知识库。")
        uploads = st.file_uploader(
            "选择 PDF / TXT / DOCX / Markdown 文件",
            type=["pdf", "txt", "docx", "md", "markdown"],
            accept_multiple_files=True,
            key="doc_uploader",
        )

        if uploads and st.button("解析并加入知识库", type="primary", key="ingest_btn"):
            all_chunks = []
            saved_names = []
            progress = st.progress(0.0)
            try:
                for i, uploaded in enumerate(uploads, 1):
                    file_path = os.path.join(
                        kb_manager.get_upload_dir(current_kb["id"]), uploaded.name
                    )
                    with open(file_path, "wb") as fh:
                        fh.write(uploaded.getbuffer())

                    docs = load_document(file_path)
                    chunks = split_documents(docs)
                    for chunk in chunks:
                        chunk.metadata["source"] = uploaded.name
                    all_chunks.extend(chunks)
                    saved_names.append(uploaded.name)
                    progress.progress(i / len(uploads))

                total = kb_manager.add_chunks(current_kb["id"], all_chunks, embeddings)
                kb_manager.update_kb_after_upload(current_kb["id"], total, saved_names)
                st.session_state["preview_kb"] = current_kb["id"]
                st.session_state["preview_chunks"] = all_chunks[:5]
                st.success(
                    f"入库完成：本次新增 {len(all_chunks)} 个片段，"
                    f"「{current_kb['name']}」现有 {total} 个片段"
                )
            except Exception as exc:
                st.error(f"文档处理失败：{exc}")

        if st.session_state.get("preview_kb") == current_kb["id"]:
            st.markdown("#### 最近入库的片段预览")
            for i, chunk in enumerate(st.session_state.get("preview_chunks", []), 1):
                with st.expander(f"片段 {i} · 来源：{chunk.metadata.get('source', 'unknown')}"):
                    st.write(chunk.page_content)

        st.markdown("#### 查看库内相关片段")
        chunk_query = st.text_input(
            "输入主题或关键词，输出知识库中最相关的片段", key="chunk_query"
        )
        if chunk_query and st.button("查找相关片段", key="find_chunks_btn"):
            with st.spinner("正在检索..."):
                hits = find_relevant_chunks(
                    current_kb["id"], embeddings, chunk_query, top_k=5
                )
            show_hits(hits)

# -------------------------------- 智能问答 --------------------------------
with tab_qa:
    st.subheader("提问")
    if current_kb:
        st.caption(f"检索范围：「{current_kb['name']}」知识库 + 必要的联网补充")
    else:
        st.caption("未选择知识库，将仅基于联网搜索回答。")

    question = st.text_area("请输入你的问题", height=100, key="question_input")
    col1, col2, col3 = st.columns(3)
    with col1:
        top_k = st.slider("参考的文档片段数", 1, 10, 4, key="top_k")
    with col2:
        enable_web = st.checkbox("文档不足时联网搜索", value=True, key="enable_web")
    with col3:
        max_web = st.slider("联网结果数", 1, 10, 5, key="max_web")

    if st.button("开始提问", type="primary", key="ask_btn") and question.strip():
        try:
            with st.spinner("正在检索知识库并生成回答..."):
                result = answer_question(
                    current_kb["id"] if current_kb else None,
                    embeddings,
                    question,
                    top_k=top_k,
                    enable_web=enable_web,
                    max_web_results=max_web,
                )
            st.session_state["last_result"] = result
        except Exception as exc:
            st.error(f"问答失败：{exc}")

    result = st.session_state.get("last_result")
    if result:
        st.markdown("### 回答")
        if result["used_web"]:
            st.info("文档资料不足以回答，已自动联网搜索补充。")
        elif not result["sufficient"] and not result["web_results"]:
            st.warning("文档资料未覆盖该问题，且联网搜索未拿到可用结果。")
        st.markdown(result["answer"])

        st.markdown("### 资料来源")
        col_doc, col_web = st.columns(2)
        with col_doc:
            st.markdown("**文档片段**")
            show_hits(result["doc_hits"])
        with col_web:
            st.markdown("**网页资料**")
            if result["web_results"]:
                st.caption(f"搜索后端：{result['web_backend']}")
                for i, item in enumerate(result["web_results"], 1):
                    url = item.get("url", "")
                    title = item.get("title") or f"网页 {i}"
                    if url:
                        st.markdown(f"{i}. [{title}]({url})")
                    else:
                        st.markdown(f"{i}. {title}")
                    st.caption((item.get("snippet") or "")[:220])
            else:
                st.caption(result["web_error"] or "未使用网页资料")
