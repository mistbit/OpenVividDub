"""Binary path resolution for FFmpeg / ffprobe, preferring `ffmpeg-full` when installed."""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

_FFMPEG_FULL_CANDIDATES = (
    Path("/opt/homebrew/opt/ffmpeg-full/bin"),
    Path("/usr/local/opt/ffmpeg-full/bin"),
)


def _is_runnable(binary: str) -> bool:
    try:
        proc = subprocess.run(
            [binary, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


@lru_cache(maxsize=2)
def _resolve_tool(tool_name: str) -> str:
    for bin_dir in _FFMPEG_FULL_CANDIDATES:
        candidate = bin_dir / tool_name
        if candidate.is_file() and _is_runnable(str(candidate)):
            return str(candidate)
    found = shutil.which(tool_name)
    if found and _is_runnable(found):
        return found
    raise FileNotFoundError(
        f"Runnable `{tool_name}` not found. Install via `brew install ffmpeg-full`."
    )


def resolve_ffmpeg() -> str:
    """Return path to `ffmpeg`, preferring a runnable keg-only `ffmpeg-full`."""
    return _resolve_tool("ffmpeg")


def resolve_ffprobe() -> str:
    """Return path to `ffprobe`, preferring a runnable keg-only `ffmpeg-full`."""
    return _resolve_tool("ffprobe")
