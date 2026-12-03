from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class QuestionResult(BaseModel):
    task_id: str
    question: str
    submitted_answer: str
    route: str
    confidence: float
    status: str
    error: str = ""


class ToolResult(BaseModel):
    ok: bool
    data: Any = None
    source: str = ""
    error: str = ""

    def as_text(self) -> str:
        return self.model_dump_json(exclude_none=True)
