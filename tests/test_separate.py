"""Unit tests for Atom 02 (`separate`) stem classification, standardization, and registry."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from open_vivid_dub.atoms.separate import separate, verify_separate
from open_vivid_dub.providers.base import BaseSeparator
from open_vivid_dub.providers.separators import (
    SEPARATOR_REGISTRY,
    _classify_stem_files,
    _standardize_wav,
    _sum_stems_to_wav,
)
from open_vivid_dub.schemas import CheckStatus, SeparateResult


def _write_wav(path: Path, samples: np.ndarray, *, sr: int = 44100, channels: int = 2) -> Path:
    pcm = (np.clip(samples, -0.99, 0.99) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_separator_registry_lists_mlx_providers() -> None:
    names = SEPARATOR_REGISTRY.list_names()
    assert "mel_band_roformer" in names
    assert "mel_band_roformer_mlx" in names
    assert "mel_band_roformer_bleedless" in names
    assert "mel_band_roformer_duality" in names
    assert "bs_roformer" in names
    assert "htdemucs" in names


def test_providers_import_without_circular_dependency() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from open_vivid_dub.providers.separators import SEPARATOR_REGISTRY",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_classify_stem_files_2stem_and_4stem(tmp_path: Path) -> None:
    v2 = tmp_path / "song_(Vocals)_roformer.wav"
    i2 = tmp_path / "song_(Instrumental)_roformer.wav"
    voc, bgms = _classify_stem_files([v2, i2])
    assert voc == v2
    assert bgms == [i2]

    v4 = tmp_path / "clip_(Vocals)_htdemucs.wav"
    d4 = tmp_path / "clip_(Drums)_htdemucs.wav"
    b4 = tmp_path / "clip_(Bass)_htdemucs.wav"
    o4 = tmp_path / "clip_(Other)_htdemucs.wav"
    voc4, bgms4 = _classify_stem_files([d4, v4, b4, o4])
    assert voc4 == v4
    assert set(bgms4) == {d4, b4, o4}

    # Regression: model filename itself contains `_vocals_` (e.g. vocals_mel_band_roformer)
    vm = tmp_path / "source_audio_48k_(vocals)_vocals_mel_band_roformer.wav"
    om = tmp_path / "source_audio_48k_(other)_vocals_mel_band_roformer.wav"
    voc_m, bgms_m = _classify_stem_files([vm, om])
    assert voc_m == vm
    assert bgms_m == [om]

    with pytest.raises(RuntimeError, match="Could not classify"):
        _classify_stem_files([tmp_path / "unknown_only.wav"])


def test_standardize_and_sum_stems_and_atom_wrapper(tmp_path: Path) -> None:
    t = np.linspace(0, 1.5, 44100 * 3 // 2, endpoint=False)
    v_sig = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    b1_sig = np.stack([0.1 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    b2_sig = np.stack([0.1 * np.sin(2 * np.pi * 330 * t)] * 2, axis=1)

    v_raw = _write_wav(tmp_path / "v_44k.wav", v_sig, sr=44100)
    b1_raw = _write_wav(tmp_path / "b1_44k.wav", b1_sig, sr=44100)
    b2_raw = _write_wav(tmp_path / "b2_44k.wav", b2_sig, sr=44100)

    v_48k = _standardize_wav(v_raw, tmp_path / "out_v.wav")
    bgm_48k = _sum_stems_to_wav([b1_raw, b2_raw], tmp_path / "out_bgm.wav")

    with wave.open(str(v_48k), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2
    with wave.open(str(bgm_48k), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2

    class _FakeSeparator(BaseSeparator):
        name = "fake"
        unloaded = False

        def separate(self, input_audio: Path, output_dir: Path) -> SeparateResult:
            output_dir.mkdir(parents=True, exist_ok=True)
            v_dst = _standardize_wav(v_raw, output_dir / "vocals.wav")
            b_dst = _standardize_wav(b1_raw, output_dir / "bgm.wav")
            return SeparateResult(
                provider="fake",
                input_audio_path=str(input_audio),
                vocals_path=str(v_dst),
                bgm_path=str(b_dst),
                sample_rate=48000,
                duration_sec=1.5,
                elapsed_sec=0.05,
            )

        def unload(self) -> None:
            self.unloaded = True

    fake = _FakeSeparator()
    res = separate(v_raw, tmp_path / "sep_out", separator_instance=fake)
    assert fake.unloaded is False  # caller owns passed instance
    ev = verify_separate(res, gt_vocals_path=v_48k, gt_bgm_path=b1_raw, min_sisdr_db=12.0)
    assert ev.status == CheckStatus.PASS
    assert ev.used_ground_truth is True


def test_fft_lag_alignment_compensates_40ms_shift() -> None:
    from open_vivid_dub.evals.separate_eval import compute_si_sdr_db

    rng = np.random.default_rng(42)
    ref = rng.standard_normal(16000 * 3).astype(np.float32) * 0.25
    # Delay by +640 samples (+40ms) and advance by -640 samples (-40ms)
    delayed = np.concatenate([np.zeros(640, dtype=np.float32), ref[:-640]])
    advanced = np.concatenate([ref[640:], np.zeros(640, dtype=np.float32)])
    assert compute_si_sdr_db(delayed, ref, align_lag=True) > 35.0
    assert compute_si_sdr_db(advanced, ref, align_lag=True) > 35.0
