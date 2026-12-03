from pathlib import Path

import pandas as pd

from agentic_course.tools.code import build_code_tools
from agentic_course.tools.spreadsheet import build_spreadsheet_tools


def _tool(tools, name):
    return next(item for item in tools if item.name == name)


def test_restricted_python_runner(tmp_path: Path):
    script = tmp_path / "answer.py"
    script.write_text("print(sum([1, 2, 3]))\n", encoding="utf-8")
    result = _tool(build_code_tools(), "run_python_file").invoke(
        {"file_path": str(script), "timeout_seconds": 3}
    )
    assert '"ok":true' in result.replace(" ", "").lower()
    assert "6" in result


def test_restricted_python_runner_blocks_os(tmp_path: Path):
    script = tmp_path / "unsafe.py"
    script.write_text("import os\nprint(os.environ)\n", encoding="utf-8")
    result = _tool(build_code_tools(), "run_python_file").invoke(
        {"file_path": str(script)}
    )
    assert '"ok":false' in result.replace(" ", "").lower()
    assert "forbidden import" in result


def test_spreadsheet_inspection_returns_rows_and_summary(tmp_path: Path):
    workbook = tmp_path / "sales.xlsx"
    pd.DataFrame(
        [
            {"item": "Burger", "kind": "food", "sales": 10.5},
            {"item": "Tea", "kind": "drink", "sales": 3.0},
        ]
    ).to_excel(workbook, index=False)
    result = _tool(build_spreadsheet_tools(), "inspect_spreadsheet").invoke(
        {"file_path": str(workbook)}
    )
    assert '"ok":true' in result.replace(" ", "").lower()
    assert "Burger" in result
    assert "13.5" in result
