from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentic_course.question_graph import (
    QuestionGraphFactory,
    _execution_details,
    _tool_rounds,
    initial_question_state,
)


def _tool_call(call_id: str) -> dict:
    return {
        "name": "web_search",
        "args": {"query": "test"},
        "id": call_id,
        "type": "tool_call",
    }


def test_initial_state_has_one_react_route_and_no_format_rules():
    state = initial_question_state(
        task_id="task-1",
        question="Return the answer in any format I specify.",
        attachment_path=None,
    )

    assert state["route"] == "react"
    assert "answer_spec" not in state
    assert len(state["messages"]) == 1


def test_tool_budget_routes_to_action_then_force_answer():
    factory = object.__new__(QuestionGraphFactory)
    factory.settings = SimpleNamespace(max_tool_rounds=1)
    first_call = AIMessage(content="", tool_calls=[_tool_call("call-1")])
    assert factory.after_think({"messages": [first_call]}) == "action"

    second_call = AIMessage(content="", tool_calls=[_tool_call("call-2")])
    assert factory.after_think({"messages": [first_call, second_call]}) == (
        "force_answer"
    )
    assert _tool_rounds([first_call, second_call]) == 2


def test_finalize_keeps_model_answer_unchanged_and_records_observation():
    messages = [
        HumanMessage(content="Return the amount."),
        AIMessage(content="", tool_calls=[_tool_call("call-1")]),
        ToolMessage(
            content='{"ok": true, "data": {"amount": 1234.5}}',
            name="web_search",
            tool_call_id="call-1",
        ),
        AIMessage(content="$1,234.50"),
    ]

    result = QuestionGraphFactory.finalize({"messages": messages})

    assert result["final_answer"] == "$1,234.50"
    assert result["route"] == "react"
    assert result["status"] == "completed"
    assert result["tool_trace"] == [
        {"tool": "web_search", "tool_call_id": "call-1", "ok": True}
    ]
    evidence, trace, errors = _execution_details(messages)
    assert evidence[0]["source"] == "web_search"
    assert trace[0]["ok"] is True
    assert errors == []
