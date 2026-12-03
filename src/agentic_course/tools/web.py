from __future__ import annotations

from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import BaseTool, tool

from ..config import Settings
from .common import tool_text


def build_web_tools(settings: Settings) -> list[BaseTool]:
    @tool
    def web_search(query: str, max_results: int = 6) -> str:
        """Search the public web. Returns titles, URLs, and result snippets."""
        try:
            from ddgs import DDGS

            limit = max(1, min(int(max_results), 10))
            search_timeout = min(settings.request_timeout_seconds, 15)
            results = list(
                DDGS(timeout=search_timeout).text(query, max_results=limit)
            )
            compact = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("href") or item.get("url") or "",
                    "snippet": item.get("body") or item.get("snippet") or "",
                }
                for item in results
            ]
            return tool_text(ok=True, data=compact, source=f"search:{query}")
        except Exception as exc:
            return tool_text(ok=False, source=f"search:{query}", error=str(exc))

    @tool
    def fetch_web_page(url: str, max_chars: int = 25_000) -> str:
        """Fetch a public HTTP(S) page and extract readable text from its HTML."""
        try:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"}:
                raise ValueError("Only http and https URLs are supported")
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 gaia-langgraph-agent/0.1"},
                timeout=settings.request_timeout_seconds,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "text" not in content_type and "html" not in content_type:
                raise ValueError(f"Unsupported content type: {content_type}")
            soup = BeautifulSoup(response.text, "html.parser")
            for element in soup(["script", "style", "noscript", "svg"]):
                element.decompose()
            title = soup.title.get_text(" ", strip=True) if soup.title else ""
            text = "\n".join(
                line.strip()
                for line in soup.get_text("\n").splitlines()
                if line.strip()
            )
            limit = max(1_000, min(int(max_chars), 50_000))
            return tool_text(
                ok=True,
                data={"title": title, "url": response.url, "text": text[:limit]},
                source=response.url,
            )
        except Exception as exc:
            return tool_text(ok=False, source=url, error=str(exc))

    return [web_search, fetch_web_page]
