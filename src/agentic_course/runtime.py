from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .config import Settings, get_settings
from .question_graph import QuestionGraphFactory, initial_question_state
from .schemas import QuestionResult
from .scoring import ScoringClient
from .state import BatchState


class AgentRuntime:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.scoring = ScoringClient(self.settings)
        self.question_graph = QuestionGraphFactory(self.settings).build(
            checkpointer=False
        )
        self.batch_graph = self._build_batch_graph()

    @staticmethod
    def dispatch_questions(state: BatchState):
        return [
            Send(
                "run_question",
                {"question_item": item, "run_id": state.get("run_id", "")},
            )
            for item in state.get("questions", [])
        ]

    def solve_question(
        self,
        *,
        question: str,
        attachment_path: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one arbitrary question and return its answer plus execution details."""
        selected_task_id = (task_id or f"playground-{uuid.uuid4().hex}").strip()
        initial = initial_question_state(
            task_id=selected_task_id,
            question=question.strip(),
            attachment_path=attachment_path,
        )
        final = self.question_graph.invoke(
            initial,
            config={"recursion_limit": self.settings.max_tool_rounds * 4 + 20},
        )
        return {
            "task_id": selected_task_id,
            "question": question.strip(),
            "submitted_answer": str(final.get("final_answer") or ""),
            "route": str(final.get("route") or "unknown"),
            "confidence": float(final.get("confidence") or 0.0),
            "status": str(final.get("status") or "unknown"),
            "error": "; ".join(final.get("errors", []))[-2_000:],
            "evidence": list(final.get("evidence", [])),
            "tool_trace": list(final.get("tool_trace", [])),
        }

    def run_question(self, state: BatchState) -> dict[str, Any]:
        item = state.get("question_item", {})
        task_id = str(item.get("task_id") or "")
        question = str(item.get("question") or "")
        try:
            attachment = self.scoring.download_attachment(item)
            solved = self.solve_question(
                question=question,
                attachment_path=str(attachment) if attachment else None,
                task_id=task_id,
            )
            result = QuestionResult(
                task_id=task_id,
                question=question,
                submitted_answer=solved["submitted_answer"],
                route=solved["route"],
                confidence=solved["confidence"],
                status=solved["status"],
                error=solved["error"],
            ).model_dump()
        except Exception as exc:
            result = QuestionResult(
                task_id=task_id,
                question=question,
                submitted_answer="",
                route="unknown",
                confidence=0.0,
                status="failed",
                error=str(exc)[:2_000],
            ).model_dump()
        return {"results": [result]}

    def submit(self, state: BatchState) -> dict[str, Any]:
        username = str(state.get("username") or "").strip()
        agent_code = str(state.get("agent_code") or "").strip()
        answers = [
            {
                "task_id": str(item.get("task_id") or "").strip(),
                "submitted_answer": str(item.get("submitted_answer") or "").strip(),
            }
            for item in state.get("results", [])
            if str(item.get("task_id") or "").strip()
        ]
        if not username:
            return {"submission_error": "Hugging Face username is missing"}
        if not agent_code:
            return {
                "submission_error": (
                    "Public agent code URL is missing. Set SPACE_ID on Hugging Face "
                    "or AGENT_CODE_URL locally."
                )
            }
        try:
            result = self.scoring.submit(
                username=username, agent_code=agent_code, answers=answers
            )
            return {"submission_result": result, "submission_error": ""}
        except Exception as exc:
            return {"submission_error": str(exc)}

    def _build_batch_graph(self):
        builder = StateGraph(BatchState)
        builder.add_node("run_question", self.run_question)
        builder.add_node("submit", self.submit)
        builder.add_conditional_edges(START, self.dispatch_questions, ["run_question"])
        builder.add_edge("run_question", "submit")
        builder.add_edge("submit", END)
        return builder.compile(checkpointer=False)

    def start_batch(
        self,
        *,
        username: str,
        agent_code: str | None = None,
        questions: list[dict[str, Any]] | None = None,
    ) -> tuple[str, BatchState]:
        run_id = uuid.uuid4().hex
        initial: BatchState = {
            "questions": questions if questions is not None else self.scoring.get_questions(),
            "results": [],
            "run_id": run_id,
            "username": username.strip(),
            "agent_code": (agent_code or self.settings.agent_code_url).strip(),
            "submission_result": {},
            "submission_error": "",
        }
        final = self.batch_graph.invoke(initial, config=self._config())
        return run_id, final

    def _config(self) -> dict[str, Any]:
        return {
            "max_concurrency": self.settings.max_concurrency,
            "recursion_limit": self.settings.max_tool_rounds * 8 + 100,
        }
