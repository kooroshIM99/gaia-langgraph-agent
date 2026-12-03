![GAIA LangGraph Agent: architecture overview](docs/assets/overview.svg)

# GAIA LangGraph Agent

**A bounded general-purpose agent with tools, batch execution, and an inspectable evidence trail.**

Python · LangGraph · Gradio · Web + Media + Spreadsheet Tools

A tool-using agent for the Hugging Face Agents Course final challenge. Each question follows one bounded ReAct graph. The agent can inspect web content, files, spreadsheets, and media, retain observations, and return a final answer. A batch graph fans questions out and gathers their raw results.

## Architecture

```mermaid
flowchart TD
  Task[Question or uploaded file] --> Think[Model decision]
  Think --> Action[Tool action]
  Action --> Tools[Web, media, vision, spreadsheet, code]
  Tools --> Observe[Evidence and observation]
  Observe --> Think
  Think --> Final[Raw final answer]
  Batch[Batch questions] --> Fanout[LangGraph Send]
  Fanout --> Think
  Final --> Aggregate[Collect answers and submit]
```

The final model answer is not manually rewritten by the batch pipeline. Tool observations and execution traces remain available for inspection.

## What is implemented

- A message-reducer state and one question graph with a fixed tool budget.
- Web search and reading, spreadsheet inspection, media processing, and vision tools.
- A restricted Python helper for supported local computation.
- A Gradio playground with file attachments and visible execution details.
- Batch fan-out, aggregation, and a single submission step.

## Setup and run

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
cp .env.example .env
```

Configure `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL_NAME`. Optional controls include `MAX_TOOL_ROUNDS`, timeouts, concurrency, and the transcription model.

```bash
python app.py
```

Open `http://127.0.0.1:7860` and use the agent playground. Evaluation submission additionally needs the course identity/code URL settings expected by the app. A successful local playground run does not imply a successful external benchmark submission.

## Verification

```bash
python -m pytest -q tests
```

**Recorded local audit — 2026-12-03:** 11 local tests passed in the existing Conda environment. They cover state reducers, graph routing, tool-budget behavior, the restricted Python helper, spreadsheet observations, batch collection, and the playground contract. The project's `.venv` lacked pytest in the first attempt; no dependencies were installed during that audit.

No live GAIA accuracy, leaderboard position, or external submission score is claimed here.

## Source map

| Responsibility | Source |
| --- | --- |
| Question loop | [question_graph.py](src/agentic_course/question_graph.py) |
| Runtime and batch behavior | [runtime.py](src/agentic_course/runtime.py) |
| Tool implementations | [tools](src/agentic_course/tools/) |
| Submission interface | [scoring.py](src/agentic_course/scoring.py) |
| Playground | [app.py](app.py) |

## Scope and attribution

This project uses the Hugging Face Agents Course challenge as its evaluation setting and LangGraph as its runtime. The surrounding local workspace also contains other labs and storefront experiments; those are not required components of this agent and should be packaged separately.

Attachment availability, external search, transcription, and the scoring service depend on outside services. Keep local observations separate from benchmark claims when reporting results.
