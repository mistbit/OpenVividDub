"""Tests for shared engine upgrades: skip-separate, partial dub, adaptive bitrate, resume."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from open_vivid_dub.atoms.dub import dub, load_speaker_refs
from open_vivid_dub.atoms.ingest import ingest, verify_ingest
from open_vivid_dub.atoms.render import _adaptive_videotoolbox_bitrate
from open_vivid_dub.atoms.separate import separate
from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.pipeline import inspect_pipeline_stages, run_pipeline
from open_vivid_dub.providers.dubbers import Qwen3MLXDubber, write_pcm16_wav
from open_vivid_dub.schemas import (
    CheckStatus,
    SpeakerRef,
    TranslatedDoc,
    TranslatedSegment,
)


def test_adaptive_videotoolbox_bitrate_source_aware() -> None:
    # Low-bitrate 720p PPT video (~771 kbps) must NOT bloat to 5500k
    assert _adaptive_videotoolbox_bitrate(1280, 720, src_bitrate_bps=771_000) == "1388k"
    # Very low bitrate respects floor
    assert _adaptive_videotoolbox_bitrate(1280, 720, src_bitrate_bps=200_000) == "1200k"
    # High bitrate respects resolution cap
    assert _adaptive_videotoolbox_bitrate(1280, 720, src_bitrate_bps=8_000_000) == "5500k"
    # Unknown source bitrate preserves default cap
    assert _adaptive_videotoolbox_bitrate(1920, 1080) == "10000k"


def test_separate_bypass_produces_valid_vocals_and_silent_bgm(tmp_path: Path) -> None:
    sr = 48000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    src = tmp_path / "source_audio_48k.wav"
    write_pcm16_wav(src, 0.25 * np.sin(2.0 * np.pi * 440.0 * t), sr)

    out_dir = tmp_path / "02_separate"
    res = separate(src, out_dir, skip=True)
    assert res.provider == "bypass"
    assert Path(res.vocals_path).exists()
    assert Path(res.bgm_path).exists()
    assert (out_dir / "separate_result.json").exists()

    with wave.open(res.bgm_path, "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2
        frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        assert int(np.max(np.abs(frames))) == 0


def test_partial_dub_updates_only_requested_segments_and_reports_progress(tmp_path: Path) -> None:
    sr = 24000
    ref_wav = tmp_path / "speaker_refs" / "SPEAKER_00.wav"
    t_ref = np.linspace(0.0, 2.0, sr * 2, dtype=np.float32)
    write_pcm16_wav(ref_wav, 0.25 * np.sin(2.0 * np.pi * 220.0 * t_ref), sr)
    refs = load_speaker_refs(ref_wav.parent)

    tr_doc = TranslatedDoc(
        provider="test",
        model="fake",
        source_lang="zh",
        target_lang="en",
        segments=[
            TranslatedSegment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=1.5,
                speaker_id="SPEAKER_00",
                source_text="第一句",
                translated_text="First line.",
                target_duration_sec=1.5,
            ),
            TranslatedSegment(
                segment_id="seg_0002",
                start_sec=2.0,
                end_sec=3.5,
                speaker_id="SPEAKER_00",
                source_text="第二句",
                translated_text="Second line.",
                target_duration_sec=1.5,
            ),
        ],
        elapsed_sec=0.1,
    )

    synth_calls: list[str] = []

    def _fake_synth(
        text: str,
        speaker_id: str,
        ref: SpeakerRef | None,
        target_dur: float,
        attempt: int,
    ) -> tuple[np.ndarray, int]:
        synth_calls.append(text)
        t = np.linspace(0.0, 1.2, int(sr * 1.2), dtype=np.float32)
        return 0.3 * np.sin(2.0 * np.pi * 300.0 * t), sr

    out_dir = tmp_path / "05_dub"
    dubber = Qwen3MLXDubber(synth_fn=_fake_synth, max_retries=0)
    full = dub(tr_doc, refs, out_dir, dubber_instance=dubber, release_memory=False)
    assert len(full.segments) == 2
    assert synth_calls == ["First line.", "Second line."]

    # Modify only seg_0002 and run incremental partial dub
    synth_calls.clear()
    progress_events: list[tuple[int, int, str]] = []
    updated_doc = tr_doc.model_copy(
        update={
            "segments": [
                tr_doc.segments[0],
                tr_doc.segments[1].model_copy(update={"translated_text": "Updated second line."}),
            ]
        }
    )
    merged = dub(
        updated_doc,
        refs,
        out_dir,
        dubber_instance=dubber,
        release_memory=False,
        segment_ids=["seg_0002"],
        progress_callback=lambda cur, tot, sid: progress_events.append((cur, tot, sid)),
    )
    assert synth_calls == ["Updated second line."]
    assert progress_events == [(1, 1, "seg_0002")]
    assert [s.segment_id for s in merged.segments] == ["seg_0001", "seg_0002"]
    assert merged.segments[0].text == "First line."
    assert merged.segments[1].text == "Updated second line."


def test_verify_ingest_downgrades_container_padding_to_warn(tmp_path: Path) -> None:
    src = create_synthetic_video(
        tmp_path / "sample.mp4", width=640, height=360, fps=25, duration_sec=2.0
    )
    res = ingest(src, tmp_path / "01_ingest")
    # Simulate Bilibili-like MP4 where video stream reports 1.78s while audio is 2.0s (+220ms)
    assert res.media_info.video is not None
    padded = res.model_copy(
        update={
            "media_info": res.media_info.model_copy(
                update={
                    "video": res.media_info.video.model_copy(
                        update={"duration_sec": round(res.media_info.duration_sec - 0.22, 4)}
                    )
                }
            )
        }
    )
    ev = verify_ingest(padded, max_av_drift_ms=50.0)
    assert ev.status == CheckStatus.WARN


def test_pipeline_stop_after_and_resume_with_stage_inspection(tmp_path: Path) -> None:
    src = create_synthetic_video(
        tmp_path / "tiny.mp4", width=320, height=180, fps=24, duration_sec=1.5
    )
    out = tmp_path / "proj"
    events: list[str] = []

    res1 = run_pipeline(
        src,
        out,
        solution="full",
        skip_separate=True,
        stop_after="02_separate",
        progress_callback=lambda e: events.append(f"{e['type']}:{e.get('stage', '')}"),
    )
    assert res1.paused_after == "02_separate"
    assert res1.steps_executed == ["01_ingest", "02_separate"]
    assert "stage_completed:01_ingest" in events
    assert "stage_completed:02_separate" in events

    stages = {s.stage_id: s for s in inspect_pipeline_stages(out, solution="full")}
    assert stages["01_ingest"].status == "completed"
    assert stages["02_separate"].status == "skipped"
    assert stages["03_transcribe"].status == "pending"

    # Re-run with resume=True should reuse cached 01 & 02 instantly
    events.clear()
    res2 = run_pipeline(
        src,
        out,
        solution="full",
        skip_separate=True,
        resume=True,
        stop_after="02_separate",
        progress_callback=lambda e: events.append(f"{e['type']}:{e.get('stage', '')}"),
    )
    assert res2.paused_after == "02_separate"
    assert "stage_cached:01_ingest" in events
    assert "stage_cached:02_separate" in events
