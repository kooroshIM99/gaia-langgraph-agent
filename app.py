from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentic_course.config import get_settings
from agentic_course.runtime import AgentRuntime

TABLE_COLUMNS = [
    "Task ID",
    "Question",
    "Submitted Answer",
    "Route",
    "Confidence",
    "Status",
    "Error",
]


@lru_cache(maxsize=1)
def get_runtime() -> AgentRuntime:
    return AgentRuntime(get_settings())


def _resolve_username(
    username_input: str, profile: gr.OAuthProfile | None
) -> str:
    if profile and profile.username:
        return str(profile.username).strip()
    return (username_input or get_settings().hf_username).strip()


def _results_frame(state: dict[str, Any]) -> pd.DataFrame:
    results = list(state.get("results", []))
    order = {
        str(item.get("task_id")): index
        for index, item in enumerate(state.get("questions", []))
    }
    results.sort(key=lambda item: order.get(str(item.get("task_id")), 10_000))
    rows = [
        {
            "Task ID": item.get("task_id", ""),
            "Question": item.get("question", ""),
            "Submitted Answer": item.get("submitted_answer", ""),
            "Route": item.get("route", ""),
            "Confidence": round(float(item.get("confidence") or 0.0), 3),
            "Status": item.get("status", ""),
            "Error": item.get("error", ""),
        }
        for item in results
    ]
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def run_playground(
    question: str, attachment_path: str | None
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    selected_question = (question or "").strip()
    if not selected_question:
        return "Enter a task first.", "", {}, {}
    selected_attachment = str(attachment_path).strip() if attachment_path else None
    try:
        result = get_runtime().solve_question(
            question=selected_question,
            attachment_path=selected_attachment,
        )
    except Exception as exc:
        return f"Task failed: {exc}", "", {}, {"errors": [str(exc)]}

    answer = str(result.get("submitted_answer") or "")
    metadata = {
        "route": result.get("route", "unknown"),
        "confidence": round(float(result.get("confidence") or 0.0), 3),
        "status": result.get("status", "unknown"),
    }
    execution = {
        "evidence": result.get("evidence", []),
        "tool_trace": result.get("tool_trace", []),
        "errors": [result["error"]] if result.get("error") else [],
    }
    status = (
        f"Completed with the {metadata['route']} loop and "
        f"confidence {metadata['confidence']}."
    )
    return status, answer, metadata, execution


def run_evaluation(
    username_input: str, profile: gr.OAuthProfile | None
) -> tuple[str, pd.DataFrame]:
    username = _resolve_username(username_input, profile)
    if not username:
        return (
            "Log in with Hugging Face or enter your username before running.",
            pd.DataFrame(columns=TABLE_COLUMNS),
        )
    try:
        runtime = get_runtime()
        run_id, state = runtime.start_batch(username=username)
        frame = _results_frame(state)
        completed = int((frame["Submitted Answer"].astype(str).str.len() > 0).sum())
        error = str(state.get("submission_error") or "").strip()
        if error:
            status = (
                f"Run {run_id} generated {completed}/{len(frame)} non-empty answers, "
                f"but automatic submission failed: {error}"
            )
        else:
            result = state.get("submission_result") or {}
            status = (
                f"Autonomous run {run_id} submitted without human edits.\n"
                f"Generated: {completed}/{len(frame)} non-empty answers\n"
                f"Score: {result.get('score', 'N/A')}%\n"
                f"Correct: {result.get('correct_count', '?')}/"
                f"{result.get('total_attempted', '?')}\n"
                f"Message: {result.get('message', '')}"
            )
        return status, frame
    except Exception as exc:
        return (
            f"Evaluation failed: {exc}",
            pd.DataFrame(columns=TABLE_COLUMNS),
        )


def run_evaluation_local(username_input: str) -> tuple[str, pd.DataFrame]:
    return run_evaluation(username_input, None)


with gr.Blocks(title="GAIA LangGraph Agent") as demo:
    gr.Markdown(
        """
        # GAIA LangGraph Agent

        Give the agent an arbitrary task in the Playground, or run the complete
        20-question autonomous Hugging Face Agents Course evaluation.
        """
    )
    with gr.Tabs():
        with gr.Tab("Agent playground"):
            gr.Markdown(
                f"""
                ### Try one task

                Model: `{get_settings().llm_model_name}`. One bounded ReAct loop
                can reason directly or use web, code, spreadsheet, audio/video,
                image, and chess tools. Attach a file only when the task needs one.
                """
            )
            playground_question = gr.Textbox(
                label="Task",
                placeholder=(
                    "Example: Find the latest population of Tokyo and return only the number."
                ),
                lines=6,
            )
            playground_attachment = gr.File(
                label="Optional attachment",
                type="filepath",
            )
            playground_button = gr.Button("Run task", variant="primary")
            playground_status = gr.Textbox(
                label="Status", interactive=False
            )
            playground_answer = gr.Textbox(
                label="Answer", lines=4, interactive=False
            )
            with gr.Row():
                playground_metadata = gr.JSON(label="ReAct run metadata")
                playground_execution = gr.JSON(label="Evidence and tool trace")
            playground_button.click(
                fn=run_playground,
                inputs=[playground_question, playground_attachment],
                outputs=[
                    playground_status,
                    playground_answer,
                    playground_metadata,
                    playground_execution,
                ],
            )

        with gr.Tab("Challenge evaluation"):
            is_space = bool(os.getenv("SPACE_ID"))
            if is_space:
                gr.LoginButton()
            else:
                gr.Markdown(
                    "Local mode: enter your Hugging Face username below. OAuth is enabled automatically inside a compute-backed Space."
                )
            username = gr.Textbox(
                label="Hugging Face username (local fallback)",
                placeholder="Used only when OAuth is unavailable",
            )
            gr.Markdown(
                "The raw agent answers are submitted automatically with no human edits."
            )
            run_button = gr.Button(
                "Run autonomous evaluation and submit", variant="primary"
            )
            status = gr.Textbox(label="Status", lines=6, interactive=False)
            answers_table = gr.DataFrame(
                headers=TABLE_COLUMNS,
                datatype=["str", "str", "str", "str", "number", "str", "str"],
                label="Submitted agent answers",
                interactive=False,
                wrap=True,
            )

            if is_space:
                run_button.click(
                    fn=run_evaluation,
                    inputs=[username],
                    outputs=[status, answers_table],
                )
            else:
                run_button.click(
                    fn=run_evaluation_local,
                    inputs=[username],
                    outputs=[status, answers_table],
                )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(debug=False, share=False)
