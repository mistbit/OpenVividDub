"""Atom 06 (`mix`) evaluator: EBU R128 loudness (LUFS), peak ceiling, overlaps, and speed limits."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pyloudnorm as pyln

from open_vivid_dub.schemas import (
    AlignedDoc,
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    MetricItem,
    MixResult,
)


def _read_wav_f64(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch)
    return arr, sr


def evaluate_mix(
    result: MixResult,
    *,
    case_id: str = "ad_hoc",
    target_lufs: float = -14.0,
    lufs_tolerance: float = 1.5,
    max_true_peak_dbtp: float = -1.0,
    max_speed_ratio: float = 1.25,
) -> AtomEvalResult:
    """Evaluate Atom 06 mixed audio loudness, true peak, overlap count, and speed limits."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    audio_p = Path(result.dubbed_audio_path)
    if not audio_p.exists() or audio_p.stat().st_size == 0:
        return AtomEvalResult(
            atom="mix",
            provider="ffmpeg+rubberband",
            status=CheckStatus.FAIL,
            metrics=[MetricItem(name="mixed_audio_present", value=False, status=CheckStatus.FAIL)],
            elapsed_sec=result.elapsed_sec,
        )

    samples, sr = _read_wav_f64(audio_p)
    meter = pyln.Meter(sr)
    lufs = round(float(meter.integrated_loudness(samples)), 2)
    peak_lin = float(np.max(np.abs(samples))) + 1e-12
    peak_db = round(float(20.0 * np.log10(peak_lin)), 2)

    lufs_ok = abs(lufs - target_lufs) <= lufs_tolerance
    peak_ok = peak_db <= max_true_peak_dbtp
    metrics.append(
        MetricItem(
            name="integrated_lufs",
            value=lufs,
            unit="LUFS",
            threshold=f"{target_lufs} ± {lufs_tolerance} LUFS",
            status=CheckStatus.PASS if lufs_ok else CheckStatus.WARN,
        )
    )
    metrics.append(
        MetricItem(
            name="sample_peak_dbfs",
            value=peak_db,
            unit="dBFS",
            threshold=f"<= {max_true_peak_dbtp} dBFS",
            higher_is_better=False,
            status=CheckStatus.PASS if peak_ok else CheckStatus.FAIL,
        )
    )

    if not peak_ok:
        anomalies.append(
            AnomalyItem(
                case_id=case_id,
                atom="mix",
                location="loudness",
                reason=f"Audio peak {peak_db} dBFS exceeds ceiling {max_true_peak_dbtp} dBFS",
                severity=CheckStatus.FAIL,
                artifact_path=str(audio_p),
            )
        )

    # Check timeline overlaps & speed ratios from AlignedDoc if present
    aligned_p = Path(result.aligned_doc_path)
    overlap_cnt = result.overlap_count
    max_spd = result.max_speed_ratio
    if aligned_p.exists():
        aligned = AlignedDoc.model_validate_json(aligned_p.read_text(encoding="utf-8"))
        segs = sorted(aligned.segments, key=lambda s: s.start_sec)
        overlap_cnt = sum(
            1 for i in range(1, len(segs)) if segs[i].start_sec < segs[i - 1].end_sec - 0.02
        )
        if segs:
            max_spd = max(s.applied_speed_ratio for s in segs)

    metrics.append(
        MetricItem(
            name="segment_overlap_count",
            value=overlap_cnt,
            threshold="== 0",
            higher_is_better=False,
            status=CheckStatus.PASS if overlap_cnt == 0 else CheckStatus.FAIL,
        )
    )
    metrics.append(
        MetricItem(
            name="max_applied_speed_ratio",
            value=round(max_spd, 3),
            unit="x",
            threshold=f"<= {max_speed_ratio}x",
            higher_is_better=False,
            status=CheckStatus.PASS if max_spd <= max_speed_ratio else CheckStatus.WARN,
        )
    )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="mix",
        provider="ffmpeg+rubberband",
        status=overall,
        used_ground_truth=False,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=result.elapsed_sec,
    )
