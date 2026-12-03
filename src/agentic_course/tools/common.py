from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schemas import ToolResult

MAX_TOOL_TEXT = 40_000


def tool_text(
    *, ok: bool, data: Any = None, source: str = "", error: str = ""
) -> str:
    result = ToolResult(ok=ok, data=data, source=source, error=error)
    text = result.as_text()
    if len(text) <= MAX_TOOL_TEXT:
        return text
    compact = {
        "ok": ok,
        "source": source,
        "error": error,
        "data": str(data)[:MAX_TOOL_TEXT] + "\n[truncated]",
    }
    return json.dumps(compact, ensure_ascii=False)


def require_file(path: str, allowed_suffixes: set[str] | None = None) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"File does not exist: {resolved}")
    if allowed_suffixes and resolved.suffix.lower() not in allowed_suffixes:
        allowed = ", ".join(sorted(allowed_suffixes))
        raise ValueError(f"Unsupported file type {resolved.suffix}; expected {allowed}")
    return resolved
