from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class QuestionState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]

    task_id: str
    question: str
    attachment_path: str | None
    route: str | None

    evidence: Annotated[list[dict[str, Any]], operator.add]
    tool_trace: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]

    candidate_answer: str | None
    final_answer: str | None
    confidence: float
    status: str


class BatchState(TypedDict, total=False):
    questions: list[dict[str, Any]]
    question_item: dict[str, Any]
    results: Annotated[list[dict[str, Any]], operator.add]
    run_id: str
    username: str
    agent_code: str
    submission_result: dict[str, Any]
    submission_error: str
