"""End-to-end integration tests for Atom 01 (`ingest`) using real FFmpeg synthetic media."""

from __future__ import annotations

from pathlib import Path

import pytest

from open_vivid_dub.atoms.ingest import ingest, verify_ingest
from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.media_tools import resolve_ffmpeg, resolve_ffprobe
from open_vivid_dub.schemas import CheckStatus, IngestResult


def test_ingest_and_verify_synthetic_mp4(tmp_path: Path) -> None:
    src = create_synthetic_video(
        tmp_path / "sample_9x16.mp4",
        width=720,
        height=1280,
        fps=30,
        duration_sec=2.0,
    )
    out_dir = tmp_path / "01_ingest"
    result = ingest(src, out_dir, copy_video=True)

    assert (out_dir / "ingest_result.json").exists()
    assert (out_dir / "media_info.json").exists()
    assert Path(result.audio_48k_path).exists()
    assert Path(result.audio_16k_mono_path).exists()
    assert result.media_info.video is not None
    assert result.media_info.video.aspect_ratio_label == "9:16"

    # Ensure JSON contract round-trips cleanly
    reloaded = IngestResult.model_validate_json(
        (out_dir / "ingest_result.json").read_text(encoding="utf-8")
    )
    eval_res = verify_ingest(reloaded, case_id="unit_9x16", max_av_drift_ms=80.0)
    assert eval_res.status == CheckStatus.PASS
    metric_map = {m.name: m for m in eval_res.metrics}
    assert metric_map["files_present"].value is True
    assert metric_map["wav_48k_stereo_valid"].value is True
    assert metric_map["wav_16k_mono_valid"].value is True


def test_media_tools_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real_ffmpeg = resolve_ffmpeg()
    real_ffprobe = resolve_ffprobe()

    monkeypatch.setenv("OVD_FFMPEG_BIN", real_ffmpeg)
    monkeypatch.setenv("OVD_FFPROBE_BIN", real_ffprobe)
    assert resolve_ffmpeg() == real_ffmpeg
    assert resolve_ffprobe() == real_ffprobe

    missing_bin = tmp_path / "nonexistent_ffmpeg"
    monkeypatch.setenv("OVD_FFMPEG_BIN", str(missing_bin))
    with pytest.raises(FileNotFoundError, match="OVD_FFMPEG_BIN"):
        resolve_ffmpeg()
