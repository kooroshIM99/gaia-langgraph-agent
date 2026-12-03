from agentic_course.runtime import AgentRuntime


class FakeBatchRuntime(AgentRuntime):
    def __init__(self):
        self.submit_calls = 0
        self.batch_graph = self._build_batch_graph()

    def run_question(self, state):
        item = state["question_item"]
        return {
            "results": [
                {
                    "task_id": item["task_id"],
                    "question": item["question"],
                    "submitted_answer": item["task_id"],
                    "route": "react",
                    "confidence": 0.75,
                    "status": "completed",
                    "error": "",
                }
            ]
        }

    def submit(self, state):
        self.submit_calls += 1
        return {
            "submission_result": {
                "correct_count": len(state["results"]),
                "total_attempted": len(state["results"]),
            }
        }


def test_batch_fans_out_then_submits_once_without_review():
    runtime = FakeBatchRuntime()
    initial = {
        "questions": [
            {"task_id": "one", "question": "First"},
            {"task_id": "two", "question": "Second"},
        ],
        "results": [],
        "run_id": "run-1",
        "username": "tester",
        "agent_code": "https://example.com/agent",
        "submission_result": {},
        "submission_error": "",
    }

    final = runtime.batch_graph.invoke(initial, config={"max_concurrency": 2})

    assert runtime.submit_calls == 1
    assert {item["task_id"] for item in final["results"]} == {"one", "two"}
    assert final["submission_result"]["total_attempted"] == 2
