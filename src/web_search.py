"""联网搜索兜底。

优先级：Tavily API > Serper API > DuckDuckGo HTML > Bing HTML。
无需任何 API Key 也能使用（DuckDuckGo / Bing）；配置了 Key 时优先走质量更高的 API。
所有网络异常都会被捕获并转换成 error 字段，不会中断问答流程。

可选环境变量：
    TAVILY_API_KEY       Tavily 搜索 Key
    SERPER_API_KEY       Serper(Google) 搜索 Key
    WEB_FETCH_PAGES=1    抓取前 2 条网页正文（默认只使用搜索摘要，更快）
"""

import os
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

TIMEOUT = 8
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"}


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def _search_tavily(query: str, max_results: int) -> list[dict]:
    resp = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": os.getenv("TAVILY_API_KEY").strip(),
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return [
        {
            "title": _clean(item.get("title")),
            "url": item.get("url", ""),
            "snippet": _clean(item.get("content")),
        }
        for item in resp.json().get("results", [])[:max_results]
    ]


def _search_serper(query: str, max_results: int) -> list[dict]:
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": os.getenv("SERPER_API_KEY").strip()},
        json={"q": query, "num": max_results},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return [
        {
            "title": _clean(item.get("title")),
            "url": item.get("link", ""),
            "snippet": _clean(item.get("snippet") or item.get("description")),
        }
        for item in resp.json().get("organic", [])[:max_results]
    ]


def _normalize_ddg_url(url: str) -> str:
    """DuckDuckGo 的跳转链接把真实地址放在 uddg 参数里。"""
    if not url:
        return ""
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and "uddg=" in parsed.query:
        target = parse_qs(parsed.query).get("uddg", [url])[0]
        return unquote(target)
    return url


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    resp = requests.get(
        "https://html.duckduckgo.com/html/",
        params={"q": query},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for item in soup.select(".result")[:max_results]:
        link = item.select_one("a.result__a")
        if not link:
            continue
        snippet = item.select_one(".result__snippet")
        results.append(
            {
                "title": _clean(link.get_text(" ")),
                "url": _normalize_ddg_url(link.get("href", "")),
                "snippet": _clean(snippet.get_text(" ") if snippet else ""),
            }
        )
    return results


def _search_bing(query: str, max_results: int) -> list[dict]:
    resp = requests.get(
        "https://www.bing.com/search",
        params={"q": query, "setlang": "zh-CN"},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for item in soup.select("li.b_algo")[:max_results]:
        link = item.select_one("h2 a")
        if not link:
            continue
        caption = item.select_one(".b_caption p")
        results.append(
            {
                "title": _clean(link.get_text(" ")),
                "url": link.get("href", ""),
                "snippet": _clean(caption.get_text(" ") if caption else ""),
            }
        )
    return results


def fetch_page_text(url: str, max_chars: int = 1600) -> str:
    """抓取网页正文摘要；失败时静默返回空字符串。"""
    if not url.startswith(("http://", "https://")):
        return ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return _clean(soup.get_text(" "))[:max_chars]
    except Exception:
        return ""


def search_web(query: str, max_results: int = 5) -> dict:
    """执行联网搜索，返回 {"results": [...], "backend": str, "error": str|None}。"""
    query = _clean(query)
    if not query:
        return {"results": [], "backend": "none", "error": "搜索内容为空"}

    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    serper_key = (os.getenv("SERPER_API_KEY") or "").strip()
    backends = []
    if tavily_key:
        backends.append(("Tavily", lambda q, n: _search_tavily(q, n)))
    if serper_key:
        backends.append(("Serper", lambda q, n: _search_serper(q, n)))
    backends.append(("DuckDuckGo", _search_duckduckgo))
    backends.append(("Bing", _search_bing))

    errors = []
    for name, func in backends:
        try:
            results = [r for r in func(query, max_results) if r.get("url") or r.get("snippet")]
            if results:
                if os.getenv("WEB_FETCH_PAGES", "0").strip() == "1":
                    for item in results[:2]:
                        content = fetch_page_text(item["url"])
                        if content:
                            item["content"] = content
                return {"results": results, "backend": name, "error": None}
            errors.append(f"{name}: 无结果")
        except Exception as exc:  # 网络不可用时继续尝试下一个引擎
            errors.append(f"{name}: {type(exc).__name__}")

    return {"results": [], "backend": "none", "error": "；".join(errors)}
