from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    llm_api_key: str
    llm_base_url: str
    llm_model_name: str = "gpt-5-mini"
    audio_transcription_model: str = "whisper-1"
    scoring_api_url: str = "https://agents-course-unit4-scoring.hf.space"
    attachment_mirror_url: str = ""
    max_concurrency: int = 3
    max_tool_rounds: int = 4
    request_timeout_seconds: int = 60
    media_timeout_seconds: int = 90
    vision_timeout_seconds: int = 90
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def agent_code_url(self) -> str:
        explicit = os.getenv("AGENT_CODE_URL", "").strip()
        if explicit:
            return explicit
        space_id = os.getenv("SPACE_ID", "").strip()
        if space_id:
            return f"https://huggingface.co/spaces/{space_id}/tree/main"
        return ""

    @property
    def hf_username(self) -> str:
        return os.getenv("HF_USERNAME", "").strip()

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.files_dir, self.media_dir, self.frames_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is missing")
    if not base_url:
        raise RuntimeError("LLM_BASE_URL is missing")

    settings = Settings(
        llm_api_key=api_key,
        llm_base_url=base_url,
        llm_model_name=os.getenv("LLM_MODEL_NAME", "gpt-5-mini").strip(),
        audio_transcription_model=os.getenv(
            "AUDIO_TRANSCRIPTION_MODEL", "whisper-1"
        ).strip(),
        scoring_api_url=os.getenv(
            "SCORING_API_URL", "https://agents-course-unit4-scoring.hf.space"
        ).strip().rstrip("/"),
        attachment_mirror_url=os.getenv("ATTACHMENT_MIRROR_URL", "")
        .strip()
        .rstrip("/"),
        max_concurrency=max(1, _int_env("MAX_CONCURRENCY", 3)),
        max_tool_rounds=max(1, _int_env("MAX_TOOL_ROUNDS", 4)),
        request_timeout_seconds=max(10, _int_env("REQUEST_TIMEOUT_SECONDS", 60)),
        media_timeout_seconds=max(10, _int_env("MEDIA_TIMEOUT_SECONDS", 90)),
        vision_timeout_seconds=max(10, _int_env("VISION_TIMEOUT_SECONDS", 90)),
    )
    settings.ensure_directories()
    return settings
