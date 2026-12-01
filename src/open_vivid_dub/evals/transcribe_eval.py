"""Atom 03 (`transcribe`) evaluator: Mixed-Chinese CER, Hungarian-matched DER (0.25s collar)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
from scipy.optimize import linear_sum_assignment

from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    MetricItem,
    TranscriptDoc,
)

_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


@dataclass(slots=True)
class DiarTurn:
    start: float
    end: float
    speaker: str


def _normalize_mixed_tokens(text: str) -> str:
    """Split Chinese characters individually while keeping English words intact (space-joined)."""
    cleaned = _PUNCT_RE.sub(" ", text.lower()).strip()
    tokens = _TOKEN_RE.findall(cleaned)
    return " ".join(tokens)


def compute_cer_mixed(hypothesis: str, reference: str) -> float:
    """Mixed Mandarin-English CER (character-level for CJK, word-level for Latin tokens)."""
    ref_norm = _normalize_mixed_tokens(reference)
    hyp_norm = _normalize_mixed_tokens(hypothesis)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return float(jiwer.wer(ref_norm, hyp_norm))


def parse_rttm(rttm_path: Path) -> list[DiarTurn]:
    """Parse standard NIST RTTM file into `(start, end, speaker)` turns."""
    turns: list[DiarTurn] = []
    for line in rttm_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            start = float(parts[3])
            dur = float(parts[4])
            spk = parts[7]
            if dur > 0:
                turns.append(DiarTurn(start=start, end=start + dur, speaker=spk))
    return turns


def compute_der(
    hyp_turns: list[DiarTurn],
    ref_turns: list[DiarTurn],
    *,
    collar_sec: float = 0.25,
    step_sec: float = 0.01,
) -> dict[str, float]:
    """Compute NIST-style Diarization Error Rate (DER) with optimal Hungarian speaker mapping.

    Returns dict with `der`, `miss_rate`, `false_alarm_rate`, `confusion_rate`,
    `ref_speakers`, `hyp_speakers`.
    """
    if not ref_turns:
        return {
            "der": 0.0 if not hyp_turns else 1.0,
            "miss_rate": 0.0,
            "false_alarm_rate": 0.0 if not hyp_turns else 1.0,
            "confusion_rate": 0.0,
            "ref_speakers": 0.0,
            "hyp_speakers": float(len({t.speaker for t in hyp_turns})),
        }

    max_t = max(
        max((t.end for t in ref_turns), default=0.0),
        max((t.end for t in hyp_turns), default=0.0),
    )
    n_frames = max(1, int(np.ceil(max_t / step_sec)))

    ref_spks = sorted({t.speaker for t in ref_turns})
    hyp_spks = sorted({t.speaker for t in hyp_turns})
    ref_idx = {s: i for i, s in enumerate(ref_spks)}
    hyp_idx = {s: i for i, s in enumerate(hyp_spks)}

    ref_mat = np.zeros((len(ref_spks), n_frames), dtype=bool)
    hyp_mat = np.zeros((len(hyp_spks), n_frames), dtype=bool)
    collar_mask = np.ones(n_frames, dtype=bool)

    for t in ref_turns:
        s_i = max(0, int(round(t.start / step_sec)))
        e_i = min(n_frames, int(round(t.end / step_sec)))
        ref_mat[ref_idx[t.speaker], s_i:e_i] = True
        if collar_sec > 0:
            c_frames = int(round(collar_sec / step_sec))
            collar_mask[max(0, s_i - c_frames) : min(n_frames, s_i + c_frames)] = False
            collar_mask[max(0, e_i - c_frames) : min(n_frames, e_i + c_frames)] = False

    for t in hyp_turns:
        s_i = max(0, int(round(t.start / step_sec)))
        e_i = min(n_frames, int(round(t.end / step_sec)))
        hyp_mat[hyp_idx[t.speaker], s_i:e_i] = True

    valid = collar_mask
    if not np.any(valid):
        valid = np.ones(n_frames, dtype=bool)

    r_eval = ref_mat[:, valid]
    h_eval = hyp_mat[:, valid]
    total_ref_speech = float(r_eval.sum())
    if total_ref_speech <= 0:
        return {
            "der": 0.0,
            "miss_rate": 0.0,
            "false_alarm_rate": 0.0,
            "confusion_rate": 0.0,
            "ref_speakers": float(len(ref_spks)),
            "hyp_speakers": float(len(hyp_spks)),
        }

    # Optimal one-to-one mapping between ref and hyp speaker labels
    mapping: dict[int, int] = {}
    if len(ref_spks) > 0 and len(hyp_spks) > 0:
        overlap = (r_eval.astype(np.int32) @ h_eval.astype(np.int32).T).astype(np.float64)
        row_ind, col_ind = linear_sum_assignment(-overlap)
        for r_i, h_i in zip(row_ind, col_ind, strict=True):
            if overlap[r_i, h_i] > 0:
                mapping[int(r_i)] = int(h_i)

    # Framewise DER accounting supporting multi-speaker overlap
    ref_counts = r_eval.sum(axis=0)
    hyp_counts = h_eval.sum(axis=0)
    missed = np.maximum(0, ref_counts - hyp_counts).sum()
    false_alarm = np.maximum(0, hyp_counts - ref_counts).sum()

    matched_frames = 0
    for r_i, h_i in mapping.items():
        matched_frames += int(np.logical_and(r_eval[r_i], h_eval[h_i]).sum())

    # Confusion = frames where both spoke (min(ref_c, hyp_c)) minus correctly mapped frames
    overlap_spoken = int(np.minimum(ref_counts, hyp_counts).sum())
    confusion = max(0, overlap_spoken - matched_frames)

    return {
        "der": float((missed + false_alarm + confusion) / total_ref_speech),
        "miss_rate": float(missed / total_ref_speech),
        "false_alarm_rate": float(false_alarm / total_ref_speech),
        "confusion_rate": float(confusion / total_ref_speech),
        "ref_speakers": float(len(ref_spks)),
        "hyp_speakers": float(len(hyp_spks)),
    }


def evaluate_transcribe(
    doc: TranscriptDoc,
    *,
    case_id: str = "ad_hoc",
    gt_transcript_path: Path | None = None,
    gt_rttm_path: Path | None = None,
    max_cer: float = 0.05,
    max_der: float = 0.10,
) -> AtomEvalResult:
    """Evaluate Atom 03 ASR CER, multi-speaker DER, and timestamp/reference sanity."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []
    used_gt = False

    # Reference-free sanity checks
    seg_count = len(doc.segments)
    monotonic = all(
        doc.segments[i].start_sec >= doc.segments[i - 1].start_sec - 1e-3
        for i in range(1, seg_count)
    )
    metrics.append(
        MetricItem(
            name="segment_count",
            value=seg_count,
            threshold="> 0",
            status=CheckStatus.PASS if seg_count > 0 else CheckStatus.FAIL,
        )
    )
    metrics.append(
        MetricItem(
            name="timestamps_monotonic",
            value=monotonic,
            threshold="True",
            status=CheckStatus.PASS if monotonic else CheckStatus.FAIL,
        )
    )

    if gt_transcript_path is not None and gt_transcript_path.exists():
        used_gt = True
        gt_doc = TranscriptDoc.model_validate_json(gt_transcript_path.read_text(encoding="utf-8"))
        ref_full = " ".join(s.text for s in gt_doc.segments)
        hyp_full = " ".join(s.text for s in doc.segments)
        cer = round(compute_cer_mixed(hyp_full, ref_full), 4)
        cer_status = (
            CheckStatus.PASS
            if cer <= max_cer
            else (CheckStatus.WARN if cer <= max_cer * 2 else CheckStatus.FAIL)
        )
        metrics.append(
            MetricItem(
                name="asr_cer",
                value=cer,
                threshold=f"<= {max_cer}",
                higher_is_better=False,
                status=cer_status,
            )
        )
        if cer_status != CheckStatus.PASS:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="transcribe",
                    location="asr_text",
                    reason=f"Mixed CER {cer:.2%} exceeds threshold {max_cer:.2%}",
                    severity=cer_status,
                )
            )

    if gt_rttm_path is not None and gt_rttm_path.exists():
        used_gt = True
        ref_turns = parse_rttm(gt_rttm_path)
        hyp_turns = [
            DiarTurn(start=s.start_sec, end=s.end_sec, speaker=s.speaker_id) for s in doc.segments
        ]
        der_stats = compute_der(hyp_turns, ref_turns)
        der = round(der_stats["der"], 4)
        der_status = (
            CheckStatus.PASS
            if der <= max_der
            else (CheckStatus.WARN if der <= max_der * 1.8 else CheckStatus.FAIL)
        )
        metrics.append(
            MetricItem(
                name="diarization_der",
                value=der,
                threshold=f"<= {max_der}",
                higher_is_better=False,
                status=der_status,
            )
        )
        metrics.append(
            MetricItem(
                name="speaker_confusion_rate",
                value=round(der_stats["confusion_rate"], 4),
                higher_is_better=False,
                status=CheckStatus.PASS
                if der_stats["confusion_rate"] <= 0.05
                else CheckStatus.WARN,
            )
        )
        spk_match = int(der_stats["hyp_speakers"]) == int(der_stats["ref_speakers"])
        metrics.append(
            MetricItem(
                name="speaker_count_exact",
                value=f"{int(der_stats['hyp_speakers'])}/{int(der_stats['ref_speakers'])}",
                threshold="exact",
                status=CheckStatus.PASS if spk_match else CheckStatus.WARN,
            )
        )
        if der_status != CheckStatus.PASS:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="transcribe",
                    location="diarization",
                    reason=(
                        f"DER {der:.2%} (miss={der_stats['miss_rate']:.2%}, "
                        f"fa={der_stats['false_alarm_rate']:.2%}, "
                        f"conf={der_stats['confusion_rate']:.2%})"
                    ),
                    severity=der_status,
                )
            )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="transcribe",
        provider=doc.provider,
        status=overall,
        used_ground_truth=used_gt,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=doc.elapsed_sec,
    )
