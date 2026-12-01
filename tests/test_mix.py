"""Unit tests for Atom 06 (`mix`): pause-borrowing, rubberband stretch, ducking & EBU R128."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from open_vivid_dub.atoms.mix import (
    MIX_SAMPLE_RATE,
    compute_ducking_gain,
    mix,
    plan_aligned_timeline,
    verify_mix,
)
from open_vivid_dub.providers.dubbers import write_pcm16_wav
from open_vivid_dub.schemas import (
    AlignedDoc,
    CheckStatus,
    DubManifest,
    DubSegment,
)


def _make_tone_wav(path: Path, dur_sec: float, freq_hz: float, amp: float = 0.25) -> Path:
    sr = 24000
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    write_pcm16_wav(path, wave, sr)
    return path


def test_plan_aligned_timeline_borrows_pauses_and_prevents_overlaps(tmp_path: Path) -> None:
    # seg_1 overruns its 2.0s slot by 0.5s, but there is a 1.0s silent gap before seg_2 -> 1.0x!
    # seg_2 overruns its 2.0s slot by 0.8s and seg_3 starts immediately -> needs rubberband stretch!
    # seg_3 is shorter than its 3.0s slot -> stays at 1.0x (never slowed down)!
    mf = DubManifest(
        provider="test",
        target_lang="en",
        segments=[
            DubSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                text="First sentence",
                target_start_sec=0.5,
                target_end_sec=2.5,
                audio_path=str(tmp_path / "s1.wav"),
                actual_duration_sec=2.5,
                sample_rate=24000,
                provider="test",
            ),
            DubSegment(
                segment_id="seg_0002",
                speaker_id="SPEAKER_01",
                text="Second tight sentence",
                target_start_sec=3.5,
                target_end_sec=5.5,
                audio_path=str(tmp_path / "s2.wav"),
                actual_duration_sec=2.8,
                sample_rate=24000,
                provider="test",
            ),
            DubSegment(
                segment_id="seg_0003",
                speaker_id="SPEAKER_00",
                text="Third short sentence",
                target_start_sec=5.55,
                target_end_sec=8.55,
                audio_path=str(tmp_path / "s3.wav"),
                actual_duration_sec=1.8,
                sample_rate=24000,
                provider="test",
            ),
        ],
        elapsed_sec=0.1,
    )

    placements, canvas_dur = plan_aligned_timeline(mf, total_duration_sec=9.0)
    assert len(placements) == 3
    assert canvas_dur >= 9.0

    # seg_1 borrowed tail pause cleanly -> exact onset preserved and 1.0x speed!
    assert placements[0].start_sec == 0.5
    assert placements[0].applied_speed_ratio == 1.0
    # Zero overlap across all adjacent pairs
    for i in range(1, len(placements)):
        assert placements[i].start_sec >= placements[i - 1].end_sec - 0.001
    # seg_3 is shorter than its slot -> stays 1.0x (never slowed down)
    assert placements[2].applied_speed_ratio == 1.0


def test_compute_ducking_gain_attenuates_during_speech_and_releases_in_silence() -> None:
    sr = MIX_SAMPLE_RATE
    bus = np.zeros((sr * 4, 2), dtype=np.float64)
    # Speech active in [1.0s, 2.0s]
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    bus[sr : 2 * sr, 0] = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    bus[sr : 2 * sr, 1] = bus[sr : 2 * sr, 0]

    gain = compute_ducking_gain(bus, sample_rate=sr, duck_db=-8.0)
    assert gain.shape == (sr * 4,)
    # Mid-speech should duck close to -8 dB (~0.398 linear)
    mid_speech_gain = float(np.mean(gain[int(1.3 * sr) : int(1.7 * sr)]))
    assert 0.35 <= mid_speech_gain <= 0.48
    # Far silence should remain near 1.0 (0 dB)
    quiet_gain = float(np.mean(gain[int(3.2 * sr) : int(3.8 * sr)]))
    assert quiet_gain >= 0.95


def test_mix_end_to_end_rubberband_bgm_ducking_and_r128_lufs(tmp_path: Path) -> None:
    s1 = _make_tone_wav(tmp_path / "s1.wav", dur_sec=2.3, freq_hz=260.0)
    s2 = _make_tone_wav(tmp_path / "s2.wav", dur_sec=2.6, freq_hz=330.0)
    bgm = _make_tone_wav(tmp_path / "bgm.wav", dur_sec=7.0, freq_hz=110.0, amp=0.18)

    mf = DubManifest(
        provider="qwen3_mlx",
        target_lang="en",
        segments=[
            DubSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                text="Welcome to OpenVividDub.",
                target_start_sec=0.5,
                target_end_sec=2.5,
                audio_path=str(s1),
                actual_duration_sec=2.3,
                sample_rate=24000,
                provider="qwen3_mlx",
            ),
            DubSegment(
                segment_id="seg_0002",
                speaker_id="SPEAKER_01",
                text="This line tests rubberband speed stretching.",
                target_start_sec=3.0,
                target_end_sec=5.2,
                audio_path=str(s2),
                actual_duration_sec=2.6,
                sample_rate=24000,
                provider="qwen3_mlx",
            ),
        ],
        elapsed_sec=0.2,
    )

    out_dir = tmp_path / "06_mix"
    res = mix(mf, out_dir, bgm_path=bgm, total_duration_sec=7.0, target_lufs=-14.0)

    assert Path(res.dubbed_audio_path).exists()
    assert Path(res.aligned_doc_path).exists()
    assert (out_dir / "mix_result.json").exists()
    assert res.overlap_count == 0
    assert res.max_speed_ratio <= 1.25
    assert res.integrated_lufs is not None and -15.5 <= res.integrated_lufs <= -12.5
    assert res.true_peak_dbtp is not None and res.true_peak_dbtp <= -1.0

    aligned = AlignedDoc.model_validate_json(Path(res.aligned_doc_path).read_text(encoding="utf-8"))
    assert len(aligned.segments) == 2

    ev = verify_mix(res, target_lufs=-14.0, lufs_tolerance=1.5, max_true_peak_dbtp=-1.0)
    assert ev.status == CheckStatus.PASS
