from __future__ import annotations

import app


class FakeRuntime:
    def solve_question(self, **kwargs):
        assert kwargs["question"] == "What is 2 + 2?"
        assert kwargs["attachment_path"] is None
        return {
            "submitted_answer": "4",
            "route": "direct",
            "confidence": 1.0,
            "status": "completed",
            "evidence": [],
            "tool_trace": [],
            "error": "",
        }


def test_run_playground_requires_question():
    status, answer, metadata, execution = app.run_playground("", None)
    assert status == "Enter a task first."
    assert answer == ""
    assert metadata == {}
    assert execution == {}


def test_run_playground_returns_execution_details(monkeypatch):
    monkeypatch.setattr(app, "get_runtime", lambda: FakeRuntime())
    status, answer, metadata, execution = app.run_playground(
        "What is 2 + 2?", None
    )
    assert "direct loop" in status
    assert answer == "4"
    assert metadata["confidence"] == 1.0
    assert execution == {"evidence": [], "tool_trace": [], "errors": []}


class FakeEvaluationRuntime:
    def start_batch(self, **kwargs):
        assert kwargs["username"] == "Koorosh99"
        return (
            "run-1",
            {
                "questions": [{"task_id": "one"}],
                "results": [
                    {
                        "task_id": "one",
                        "question": "Question",
                        "submitted_answer": "Answer",
                        "route": "react",
                        "confidence": 0.75,
                        "status": "completed",
                        "error": "",
                    }
                ],
                "submission_result": {
                    "score": 100.0,
                    "correct_count": 1,
                    "total_attempted": 1,
                    "message": "ok",
                },
                "submission_error": "",
            },
        )


def test_evaluation_submits_raw_answers_without_review(monkeypatch):
    monkeypatch.setattr(app, "get_runtime", lambda: FakeEvaluationRuntime())

    status, frame = app.run_evaluation_local("Koorosh99")

    assert "without human edits" in status
    assert "Score: 100.0%" in status
    assert frame.iloc[0]["Submitted Answer"] == "Answer"
