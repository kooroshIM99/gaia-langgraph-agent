from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

import requests

from .config import Settings


class ScoringClient:
    def __init__(self, settings: Settings):
        self.base_url = settings.scoring_api_url
        self.attachment_mirror_url = settings.attachment_mirror_url
        self.timeout = settings.request_timeout_seconds
        self.files_dir = settings.files_dir
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "gaia-langgraph-agent/0.1"})

    def get_questions(self) -> list[dict[str, Any]]:
        response = self.session.get(f"{self.base_url}/questions", timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            raise ValueError("Questions endpoint did not return a list")
        return data

    def download_attachment(self, item: dict[str, Any]) -> Path | None:
        file_name = str(item.get("file_name") or item.get("file") or "").strip()
        task_id = str(item.get("task_id") or "").strip()
        if not file_name or not task_id:
            return None

        suffix = Path(file_name).suffix
        target = self.files_dir / f"{task_id}{suffix}"
        if target.exists() and target.stat().st_size > 0:
            return target

        response = self.session.get(
            f"{self.base_url}/files/{task_id}", timeout=self.timeout
        )
        if response.status_code == 404 and self.attachment_mirror_url:
            response = self.session.get(
                f"{self.attachment_mirror_url}/{file_name}", timeout=self.timeout
            )
        response.raise_for_status()
        if not suffix:
            content_type = response.headers.get("content-type", "").split(";", 1)[0]
            suffix = mimetypes.guess_extension(content_type) or ""
            target = self.files_dir / f"{task_id}{suffix}"
        target.write_bytes(response.content)
        return target

    def submit(
        self,
        *,
        username: str,
        agent_code: str,
        answers: list[dict[str, str]],
    ) -> dict[str, Any]:
        payload = {
            "username": username.strip(),
            "agent_code": agent_code.strip(),
            "answers": answers,
        }
        response = self.session.post(
            f"{self.base_url}/submit", json=payload, timeout=max(60, self.timeout)
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Submit endpoint did not return an object")
        return data
