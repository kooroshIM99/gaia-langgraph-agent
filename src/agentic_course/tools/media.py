from __future__ import annotations

from pathlib import Path

from langchain_core.tools import BaseTool, tool
from openai import OpenAI

from ..config import Settings
from .common import require_file, tool_text
from .vision import build_vision_tools

AUDIO_SUFFIXES = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}


def build_media_tools(settings: Settings) -> list[BaseTool]:
    client = OpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.media_timeout_seconds,
        max_retries=0,
    )

    @tool
    def transcribe_audio(file_path: str, prompt: str = "") -> str:
        """Transcribe a completed local audio file with the configured Whisper model."""
        try:
            path = require_file(file_path, AUDIO_SUFFIXES)
            if path.stat().st_size > 25 * 1024 * 1024:
                raise ValueError("Audio file exceeds the 25 MB transcription limit")
            kwargs = {
                "model": settings.audio_transcription_model,
                "file": path,
                "response_format": "text",
            }
            if prompt.strip():
                kwargs["prompt"] = prompt.strip()[:1_000]
            result = client.audio.transcriptions.create(**kwargs)
            transcript = result if isinstance(result, str) else getattr(result, "text", str(result))
            return tool_text(
                ok=True,
                data={"transcript": transcript},
                source=f"{settings.audio_transcription_model}:{path}",
            )
        except Exception as exc:
            return tool_text(ok=False, source=file_path, error=str(exc))

    @tool
    def download_youtube_audio(url: str) -> str:
        """Download audio from a YouTube URL for subsequent transcription."""
        try:
            from yt_dlp import YoutubeDL

            output_template = str(settings.media_dir / "%(id)s.%(ext)s")
            options = {
                "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
                "outtmpl": output_template,
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "max_filesize": 25 * 1024 * 1024,
            }
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
                path = Path(ydl.prepare_filename(info)).resolve()
            return tool_text(
                ok=True,
                data={"file_path": str(path), "title": info.get("title", "")},
                source=url,
            )
        except Exception as exc:
            return tool_text(ok=False, source=url, error=str(exc))

    @tool
    def download_youtube_video(url: str) -> str:
        """Download a reasonably sized YouTube video for visual frame inspection."""
        try:
            from yt_dlp import YoutubeDL

            output_template = str(settings.media_dir / "%(id)s.%(ext)s")
            options = {
                "format": "best[height<=720][ext=mp4]/best[height<=720]/best",
                "outtmpl": output_template,
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "max_filesize": 200 * 1024 * 1024,
            }
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
                path = Path(ydl.prepare_filename(info)).resolve()
            return tool_text(
                ok=True,
                data={
                    "file_path": str(path),
                    "title": info.get("title", ""),
                    "duration": info.get("duration"),
                },
                source=url,
            )
        except Exception as exc:
            return tool_text(ok=False, source=url, error=str(exc))

    @tool
    def sample_video_frames(
        file_path: str, interval_seconds: float = 2.0, max_frames: int = 24
    ) -> str:
        """Extract evenly spaced JPEG frames from a local video and return their paths."""
        try:
            import cv2

            path = require_file(file_path, VIDEO_SUFFIXES)
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError("Could not open video")
            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = frame_count / fps if frame_count else 0.0
            interval = max(0.25, float(interval_seconds))
            limit = max(1, min(int(max_frames), 60))
            output_dir = settings.frames_dir / path.stem
            output_dir.mkdir(parents=True, exist_ok=True)
            frames = []
            timestamp = 0.0
            while len(frames) < limit and (duration <= 0 or timestamp <= duration):
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1_000)
                ok, frame = capture.read()
                if not ok:
                    break
                target = output_dir / f"frame_{len(frames):03d}_{timestamp:.2f}s.jpg"
                cv2.imwrite(str(target), frame)
                frames.append({"timestamp_seconds": round(timestamp, 3), "file_path": str(target)})
                timestamp += interval
            capture.release()
            return tool_text(
                ok=True,
                data={"duration_seconds": duration, "frames": frames},
                source=str(path),
            )
        except Exception as exc:
            return tool_text(ok=False, source=file_path, error=str(exc))

    vision_tools = build_vision_tools(settings)
    inspect_image = next(tool for tool in vision_tools if tool.name == "inspect_image")
    return [
        transcribe_audio,
        download_youtube_audio,
        download_youtube_video,
        sample_video_frames,
        inspect_image,
    ]
