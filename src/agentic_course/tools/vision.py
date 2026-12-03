from __future__ import annotations

import base64
import mimetypes
import shutil
from pathlib import Path

import chess
import chess.engine
from langchain_core.tools import BaseTool, tool
from openai import OpenAI

from ..config import Settings
from .common import require_file, tool_text

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content)


def build_vision_tools(settings: Settings) -> list[BaseTool]:
    client = OpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.vision_timeout_seconds,
        max_retries=0,
    )

    @tool
    def inspect_image(file_path: str, instruction: str) -> str:
        """Inspect a local image with the vision model using a precise instruction."""
        try:
            path = require_file(file_path, IMAGE_SUFFIXES)
            response = client.chat.completions.create(
                model=settings.llm_model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    instruction
                                    + "\nReport visible facts and uncertainty. Do not invent details."
                                    " For board or grid images, use the visible coordinate"
                                    " labels, scan every cell systematically, and double-check"
                                    " that no occupied cell was skipped."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": _image_data_url(path), "detail": "high"},
                            },
                        ],
                    }
                ],
                reasoning_effort="low",
                max_completion_tokens=6_000,
            )
            text = _message_text(response.choices[0].message)
            if not text:
                finish_reason = response.choices[0].finish_reason
                raise RuntimeError(
                    f"Vision model returned no text (finish_reason={finish_reason})"
                )
            return tool_text(ok=True, data={"description": text}, source=str(path))
        except Exception as exc:
            return tool_text(ok=False, source=file_path, error=str(exc))

    @tool
    def analyze_chess_fen(fen: str, time_limit_seconds: float = 2.0) -> str:
        """Use Stockfish to find the best move for a chess position in FEN notation."""
        try:
            board = chess.Board(fen)
            engine_path = (
                shutil.which("stockfish")
                or ("/usr/games/stockfish" if Path("/usr/games/stockfish").exists() else "")
            )
            if not engine_path:
                raise RuntimeError("Stockfish binary is not installed")
            limit = max(0.1, min(float(time_limit_seconds), 10.0))
            with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
                info = engine.analyse(board, chess.engine.Limit(time=limit), multipv=3)
            lines = []
            for item in info:
                pv = item.get("pv", [])
                if not pv:
                    continue
                first_move = pv[0]
                lines.append(
                    {
                        "san": board.san(first_move),
                        "uci": first_move.uci(),
                        "score": str(item.get("score", "")),
                        "pv_uci": [move.uci() for move in pv[:8]],
                    }
                )
            return tool_text(ok=True, data={"fen": fen, "lines": lines}, source="stockfish")
        except Exception as exc:
            return tool_text(ok=False, source="stockfish", error=str(exc))

    return [inspect_image, analyze_chess_fen]
