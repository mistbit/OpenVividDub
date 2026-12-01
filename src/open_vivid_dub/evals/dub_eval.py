"""Atom 05 (`dub`) evaluator: Acoustic hygiene, duration fit, round-trip WER & SIM/MOS."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    DubManifest,
    MetricItem,
)


def _inspect_wav_hygiene(wav_path: Path) -> tuple[float, float, float]:
    """Return `(duration_sec, rms_dbfs, clipping_ratio)` for a PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if n_frames == 0:
        return 0.0, -100.0, 0.0
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(arr**2) + 1e-12)))
    clipping = float(np.mean(np.abs(arr) >= 0.995))
    return n_frames / sr, rms_db, clipping


def evaluate_dub(
    manifest: DubManifest,
    *,
    case_id: str = "ad_hoc",
    max_roundtrip_wer: float = 0.05,
    min_speaker_sim: float = 0.65,
    max_duration_ratio: float = 1.25,
) -> AtomEvalResult:
    """Evaluate Atom 05 synthesized segments for clipping, dead audio, timing, WER & speaker SIM."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    if not manifest.segments:
        return AtomEvalResult(
            atom="dub",
            provider=manifest.provider,
            status=CheckStatus.FAIL,
            metrics=[MetricItem(name="dub_segment_count", value=0, status=CheckStatus.FAIL)],
            anomalies=[
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location="manifest",
                    reason="No dubbed segments present in manifest.",
                    severity=CheckStatus.FAIL,
                )
            ],
            elapsed_sec=manifest.elapsed_sec,
            estimated_cost_cny=manifest.estimated_cost_cny,
        )

    dead_count = 0
    clipping_max = 0.0
    dur_ratios: list[float] = []
    wers: list[float] = []
    sims: list[float] = []

    for seg in manifest.segments:
        p = Path(seg.audio_path)
        if not p.exists() or p.stat().st_size == 0:
            dead_count += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location=seg.segment_id,
                    reason="Missing or empty synthesized WAV.",
                    severity=CheckStatus.FAIL,
                )
            )
            continue

        actual_dur, rms_db, clip = _inspect_wav_hygiene(p)
        clipping_max = max(clipping_max, clip)
        if actual_dur < 0.15 or rms_db < -48.0:
            dead_count += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location=seg.segment_id,
                    reason=(
                        f"Dead/silent dubbed audio (dur={actual_dur:.2f}s, rms={rms_db:.1f}dBFS)"
                    ),
                    severity=CheckStatus.FAIL,
                    artifact_path=str(p),
                )
            )

        target_dur = max(0.3, seg.target_end_sec - seg.target_start_sec)
        ratio = actual_dur / target_dur
        dur_ratios.append(ratio)
        if ratio > max_duration_ratio:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location=seg.segment_id,
                    reason=(
                        f"Dubbed audio overruns window: "
                        f"{actual_dur:.2f}s vs {target_dur:.2f}s ({ratio:.2f}x)"
                    ),
                    severity=CheckStatus.WARN,
                    artifact_path=str(p),
                )
            )

        if seg.roundtrip_wer is not None:
            wers.append(seg.roundtrip_wer)
            if seg.roundtrip_wer > max_roundtrip_wer:
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="dub",
                        location=seg.segment_id,
                        reason=(
                            f"Round-trip ASR WER {seg.roundtrip_wer:.2%} > {max_roundtrip_wer:.2%}"
                        ),
                        severity=CheckStatus.WARN,
                        artifact_path=str(p),
                    )
                )
        if seg.speaker_sim is not None:
            sims.append(seg.speaker_sim)

    metrics.append(
        MetricItem(
            name="dead_or_missing_segments",
            value=dead_count,
            threshold="== 0",
            higher_is_better=False,
            status=CheckStatus.PASS if dead_count == 0 else CheckStatus.FAIL,
        )
    )
    metrics.append(
        MetricItem(
            name="max_clipping_ratio",
            value=round(clipping_max, 5),
            threshold="<= 0.005",
            higher_is_better=False,
            status=CheckStatus.PASS if clipping_max <= 0.005 else CheckStatus.WARN,
        )
    )
    p95_dur = round(float(np.percentile(dur_ratios, 95)), 3) if dur_ratios else 0.0
    metrics.append(
        MetricItem(
            name="duration_ratio_p95",
            value=p95_dur,
            unit="x",
            threshold=f"<= {max_duration_ratio}x",
            higher_is_better=False,
            status=CheckStatus.PASS if p95_dur <= max_duration_ratio else CheckStatus.WARN,
        )
    )
    if wers:
        mean_wer = round(float(np.mean(wers)), 4)
        metrics.append(
            MetricItem(
                name="roundtrip_wer_mean",
                value=mean_wer,
                threshold=f"<= {max_roundtrip_wer}",
                higher_is_better=False,
                status=CheckStatus.PASS if mean_wer <= max_roundtrip_wer else CheckStatus.WARN,
            )
        )
    if sims:
        mean_sim = round(float(np.mean(sims)), 4)
        metrics.append(
            MetricItem(
                name="speaker_cosine_sim_mean",
                value=mean_sim,
                threshold=f">= {min_speaker_sim}",
                higher_is_better=True,
                status=CheckStatus.PASS if mean_sim >= min_speaker_sim else CheckStatus.WARN,
            )
        )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="dub",
        provider=manifest.provider,
        status=overall,
        used_ground_truth=bool(wers or sims),
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=manifest.elapsed_sec,
        estimated_cost_cny=manifest.estimated_cost_cny,
    )
