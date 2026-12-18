# RAG 私有文档问答系统

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)

![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)

![LangChain](https://img.shields.io/badge/Orchestration-LangChain-green.svg)

![License](https://img.shields.io/badge/License-MIT-yellow.svg)

一个面向私有文档的 RAG（检索增强生成）问答系统。按主题建立多个独立知识库，文档可随时追加；问答时**优先使用你的文档**，文档中没有答案时**自动联网搜索补充**，并清晰标注每条回答的资料来源。

> A private document QA system built with RAG. Create topic-scoped knowledge bases, add documents anytime, and fall back to web search when your documents don't have the answer — with traceable sources.

---

## 核心特性

| 特性         | 说明                                                           |
| ---------- | ------------------------------------------------------------ |
| **多知识库**   | 每个主题一个独立 FAISS 索引，可新建 / 切换 / 删除，文档追加时互不覆盖                    |
| **随时给文档**  | 支持 PDF / TXT / DOCX / Markdown，一次可上传多个文件                     |
| **相关片段输出** | 上传后展示入库片段，可按关键词检索库内最相关片段及相似度                                 |
| **文档优先问答** | 检索后由大模型判定资料是否充分，避免“沾边就硬答”                                    |
| **联网兜底**   | 资料不足时依次尝试 Tavily → Serper → DuckDuckGo → Bing，无需 API Key 也能用 |
| **来源可追溯**  | 回答标注 `[文档]` 或 `[网页:标题](链接)`，界面分栏展示命中片段与网页来源                  |

## 工作链路

**离线建库（5 步）**

```mermaid
flowchart LR
    A[多格式文档<br/>PDF/TXT/DOCX/MD] --> B[解析与切分<br/>500 字符 / 100 重叠]
    B --> C[BGE 中文向量化<br/>bge-base-zh-v1.5]
    C --> D[FAISS 按主题建库<br/>增量追加]
```

**在线问答（4 步）**

```mermaid
flowchart LR
    A[相似度检索<br/>Top-K 4 / 阈值 1.0] --> B{资料充分?}
    B -->|是| D[合并上下文]
    B -->|否| C[联网搜索<br/>4 级后端降级]
    C --> D
    D --> E[大模型生成<br/>强制来源标注]
```

## 快速开始

### 1. 环境要求

- Python 3.10+
- 可访问 DeepSeek API（用于生成回答）
- 首次运行需联网下载 BGE 向量模型（或配置本地模型路径）

### 2. 安装依赖

```bash
git clone <your-repo-url>
cd rag-private-qa
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirement.txt
```

### 3. 配置密钥

```bash
cp .env.example .env
```

编辑 `.env`，填入 DeepSeek API Key（必填）：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
```

> `.env` 已在 `.gitignore` 中，**不会被提交到 GitHub**。请勿把真实密钥写进任何源码或文档。

### 4. 启动

```bash
streamlit run app.py
```

浏览器打开终端提示的地址（默认 `http://localhost:8501`）。先创建知识库并上传文档，然后在“智能问答”页提问。

## 配置项

在 `.env` 中设置，完整示例见 `.env.example`。

| 变量                 | 说明                         | 默认值                     |
| ------------------ | -------------------------- | ----------------------- |
| `DEEPSEEK_API_KEY` | DeepSeek API Key（**必填**）   | -                       |
| `DEEPSEEK_MODEL`   | 对话模型                       | `deepseek-chat`         |
| `BGE_MODEL_PATH`   | 本地 BGE 模型目录；不填则在线加载        | `BAAI/bge-base-zh-v1.5` |
| `BGE_DEVICE`       | 向量模型运行设备                   | `cpu`                   |
| `KB_ROOT`          | 知识库存储根目录                   | `data/kbs`              |
| `DOC_MAX_DISTANCE` | 文档片段相关阈值（L2 距离，越小越严格）      | `1.0`                   |
| `TAVILY_API_KEY`   | Tavily 搜索 Key（可选，优先级最高）    | -                       |
| `SERPER_API_KEY`   | Serper / Google 搜索 Key（可选） | -                       |
| `WEB_FETCH_PAGES`  | 设为 `1` 时抓取前两条网页正文，答案更充分但更慢 | `0`                     |

联网搜索**无需 API Key**：未配置 Key 时自动使用 DuckDuckGo HTML，失败后再尝试 Bing HTML；单个后端超时 8 秒即降级，不会中断问答。

## 项目结构

```
.
├── app.py                  # Streamlit 界面：知识库管理、文档入库、相关片段、问答
├── src/
│   ├── kb_manager.py       # 知识库登记与索引管理（每库独立目录）
│   ├── vectorstore.py      # FAISS 索引底层操作
│   ├── loaders.py          # 文档加载（PDF/TXT/DOCX/Markdown）
│   ├── splitter.py         # 文本切分（500 字符 / 100 重叠）
│   ├── embeddings.py       # BGE 中文向量模型
│   ├── rag_chain.py        # 检索 → 充分性判定 → 联网兜底 → 生成回答
│   └── web_search.py       # 多后端联网搜索与异常兜底
├── data/kbs/               # 知识库索引与上传文档（运行后生成，已 gitignore）
├── requirement.txt
├── .env.example            
└── .gitignore
```

## 常见问题

**Q：首次启动下载 BGE 模型很慢 / 失败？**  
A：确保能访问 Hugging Face。也可手动下载 `bge-base-zh-v1.5`，在 `.env` 中配置 `BGE_MODEL_PATH=D:\models\bge-base-zh-v1.5` 指向本地目录。

**Q：没有搜索 API Key 可以用联网兜底吗？**  
A：可以。未配置 Key 时自动走 DuckDuckGo / Bing 的 HTML 搜索；只是结果质量与稳定性略低于付费 API。

**Q：文档里检索不到答案时会怎样？**  
A：系统会先判定文档资料是否充分，不足时触发联网搜索，并在回答中标注来源来自网页；如果两者都没有依据，会明确说明无法回答，不会编造。

## 安全说明

- FAISS 索引仅从本地加载（`allow_dangerous_deserialization=True`），请勿加载来源不明的索引文件。

## License

MIT License。可自由使用、修改和分发，请保留版权声明。
