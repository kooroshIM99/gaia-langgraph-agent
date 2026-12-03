from __future__ import annotations

from langchain_openai import ChatOpenAI

from .config import Settings


def build_chat_model(settings: Settings, *, max_tokens: int = 4_000) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model_name,
        timeout=settings.request_timeout_seconds,
        # ReAct owns the control flow; hidden transport retries make batch
        # latency unpredictable and duplicate expensive model calls.
        max_retries=0,
        max_completion_tokens=max_tokens,
    )
