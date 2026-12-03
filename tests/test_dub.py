"""Unit tests for Atom 05 (`dub`) MLX voice cloning pipeline, hygiene, WER, & registry."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from open_vivid_dub.atoms.dub import dub, load_speaker_refs, verify_dub
from open_vivid_dub.evals.dub_eval import compute_english_wer
from open_vivid_dub.providers.dubbers import (
    DUBBER_REGISTRY,
    Qwen3MLXDubber,
    assess_segment_audio,
    list_ui_dubber_metadata,
    resolve_qwen3_language,
    trim_and_normalize_waveform,
    write_pcm16_wav,
)
from open_vivid_dub.schemas import (
    CheckStatus,
    SpeakerRef,
    TranslatedDoc,
    TranslatedSegment,
)


def test_dubber_registry_and_no_circular_import() -> None:
    names = DUBBER_REGISTRY.list_names()
    assert "qwen3_mlx" in names
    assert "qwen3_mlx_icl" in names
    assert "qwen3_mlx_0.6b" in names
    assert "chatterbox_mlx" in names

    proc = subprocess.run(
        [sys.executable, "-c", "from open_vivid_dub.providers.dubbers import DUBBER_REGISTRY"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_resolve_language_and_english_wer() -> None:
    assert resolve_qwen3_language("en") == "english"
    assert resolve_qwen3_language("zh") == "chinese"
    assert resolve_qwen3_language("auto") == "auto"

    assert compute_english_wer("Don't worry, it's 6 miles!", "Don’t worry—it's six miles.") == 0.0
    assert compute_english_wer("Hello world", "Hello brave world") == round(1 / 3, 4)


def test_trim_and_normalize_prevents_clipping_and_strips_silence() -> None:
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, dtype=np.float32)
    tone = 1.8 * np.sin(2.0 * np.pi * 220.0 * t)  # Deliberately clipping > 1.0
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), tone, np.zeros(sr, dtype=np.float32)])

    clean = trim_and_normalize_waveform(padded, sr)
    dur = clean.size / sr
    assert 0.95 <= dur <= 1.25  # Stripped ~1.9s of pure silence
    assert float(np.max(np.abs(clean))) <= 0.90  # No digital clipping

    ok, _reason, _ = assess_segment_audio(clean, sr, target_duration_sec=1.1)
    assert ok

    # Dead silence must fail assessment
    ok_dead, reason_dead, _ = assess_segment_audio(
        np.zeros(sr, dtype=np.float32), sr, target_duration_sec=1.0
    )
    assert not ok_dead and "dead" in reason_dead

    # Runaway 10s audio on 2s window must fail assessment
    runaway = 0.2 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0.0, 10.0, sr * 10, dtype=np.float32))
    ok_run, reason_run, _ = assess_segment_audio(runaway, sr, target_duration_sec=2.0)
    assert not ok_run and "runaway" in reason_run


def test_dub_auto_retries_dead_audio_and_persists_manifest(tmp_path: Path) -> None:
    sr = 24000
    ref_wav = tmp_path / "speaker_refs" / "SPEAKER_00.wav"
    t_ref = np.linspace(0.0, 3.0, sr * 3, dtype=np.float32)
    write_pcm16_wav(ref_wav, 0.25 * np.sin(2.0 * np.pi * 200.0 * t_ref), sr)

    loaded_refs = load_speaker_refs(ref_wav.parent)
    assert len(loaded_refs) == 1
    assert loaded_refs[0].speaker_id == "SPEAKER_00"

    tr_doc = TranslatedDoc(
        provider="test",
        model="fake",
        source_lang="zh",
        target_lang="en",
        segments=[
            TranslatedSegment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=2.5,
                speaker_id="SPEAKER_00",
                source_text="你好，欢迎来到评测。",
                translated_text="Hello, welcome to the benchmark.",
                target_duration_sec=2.5,
            )
        ],
        elapsed_sec=0.1,
    )

    attempts_seen: list[int] = []

    def _fake_synth(
        text: str,
        speaker_id: str,
        ref: SpeakerRef | None,
        target_dur: float,
        attempt: int,
    ) -> tuple[np.ndarray, int]:
        attempts_seen.append(attempt)
        assert ref is not None and ref.speaker_id == "SPEAKER_00"
        if attempt == 0:
            # First attempt returns dead silence -> triggers automatic retry
            return np.zeros(int(sr * 0.5), dtype=np.float32), sr
        t = np.linspace(0.0, 2.2, int(sr * 2.2), dtype=np.float32)
        return 0.3 * np.sin(2.0 * np.pi * 300.0 * t), sr

    dubber = Qwen3MLXDubber(synth_fn=_fake_synth, max_retries=2)
    out_dir = tmp_path / "05_dub"
    manifest = dub(tr_doc, loaded_refs, out_dir, dubber_instance=dubber, release_memory=False)

    assert attempts_seen == [0, 1]
    assert (out_dir / "dub_manifest.json").exists()
    assert len(manifest.segments) == 1
    seg = manifest.segments[0]
    assert seg.retry_count == 1
    assert Path(seg.audio_path).exists()
    assert 2.0 <= seg.actual_duration_sec <= 2.4

    ev = verify_dub(manifest, speaker_refs=loaded_refs, compute_wer=False, compute_sim=False)
    assert ev.status == CheckStatus.PASS


def test_list_ui_dubber_metadata_curates_and_orders_options() -> None:
    items = list_ui_dubber_metadata(default_provider="qwen3_mlx")
    ids = [m.id for m in items]
    assert ids == ["qwen3_mlx", "qwen3_mlx_icl"]
    assert items[0].recommended is True
    assert items[0].requires_clean_vocals is False
    assert items[1].recommended is False
    assert items[1].requires_clean_vocals is True

    # Explicitly configured hidden default still surfaces first
    override_items = list_ui_dubber_metadata(default_provider="qwen3_mlx_0.6b")
    assert [m.id for m in override_items] == ["qwen3_mlx_0.6b", "qwen3_mlx", "qwen3_mlx_icl"]
