"""Synthetic video fixture generator for offline smoke tests & ground-truth benchmarks."""

from __future__ import annotations

import subprocess
from pathlib import Path

from open_vivid_dub.media_tools import resolve_ffmpeg


def create_synthetic_video(
    output_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_sec: float = 3.0,
    audio_freq_hz: int = 440,
) -> Path:
    """Create a deterministic clean MP4 (H.264 + AAC 48kHz stereo) using FFmpeg.

    Useful for zero-download unit tests, smoke verification, and synthetic clean-video
    baselines before burning in test subtitles.
    """
    out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_ffmpeg(),
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={audio_freq_hz}:sample_rate=48000:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-shortest",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to synthesize video: {proc.stderr.strip()}")
    return out
