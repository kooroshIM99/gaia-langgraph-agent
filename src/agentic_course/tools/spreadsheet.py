from __future__ import annotations

from typing import Any

import pandas as pd
from langchain_core.tools import BaseTool, tool

from .common import require_file, tool_text


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def build_spreadsheet_tools() -> list[BaseTool]:
    @tool
    def inspect_spreadsheet(file_path: str, max_rows_per_sheet: int = 500) -> str:
        """Inspect an Excel workbook, returning sheet schemas and row data for calculation."""
        try:
            path = require_file(file_path, {".xlsx", ".xls"})
            workbook = pd.ExcelFile(path)
            payload: dict[str, Any] = {"file": str(path), "sheets": {}}
            for sheet_name in workbook.sheet_names:
                frame = pd.read_excel(path, sheet_name=sheet_name)
                row_limit = max(1, min(int(max_rows_per_sheet), 1_000))
                rows = [
                    {str(key): _json_value(value) for key, value in row.items()}
                    for row in frame.head(row_limit).to_dict(orient="records")
                ]
                numeric_summary = {}
                for column in frame.select_dtypes(include="number").columns:
                    numeric_summary[str(column)] = {
                        "sum": _json_value(frame[column].sum()),
                        "min": _json_value(frame[column].min()),
                        "max": _json_value(frame[column].max()),
                    }
                payload["sheets"][sheet_name] = {
                    "shape": [int(frame.shape[0]), int(frame.shape[1])],
                    "columns": [str(column) for column in frame.columns],
                    "rows": rows,
                    "rows_truncated": len(frame) > row_limit,
                    "numeric_summary": numeric_summary,
                }
            return tool_text(ok=True, data=payload, source=str(path))
        except Exception as exc:
            return tool_text(ok=False, source=file_path, error=str(exc))

    return [inspect_spreadsheet]
