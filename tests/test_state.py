from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from agentic_course.question_graph import initial_question_state
from agentic_course.state import QuestionState


def test_question_state_uses_message_reducer():
    builder = StateGraph(QuestionState)
    builder.add_node("append", lambda state: {"messages": [HumanMessage(content="two")]})
    builder.add_edge(START, "append")
    builder.add_edge("append", END)
    graph = builder.compile()

    initial = initial_question_state(
        task_id="task-1", question="Question one", attachment_path=None
    )
    result = graph.invoke(initial)

    assert [message.content for message in result["messages"]] == [
        "Task ID: task-1\nQuestion: Question one\nLocal attachment path: none",
        "two",
    ]
