"""Atom 07 (`detect_subs` & `erase`) evaluators: F1/IoU, logo FP rate, mask PSNR, VMAF, flicker."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from open_vivid_dub.evals.transcribe_eval import compute_cer_mixed
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    BBox,
    CheckStatus,
    EraseResult,
    MetricItem,
    SubtitleMaskDoc,
)


def compute_bbox_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return float(inter / max(1, union))


def _temporal_iou(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    if inter <= 0.0:
        return 0.0
    union = max(e1, e2) - min(s1, s2)
    return float(inter / max(1e-6, union))


def evaluate_detect_subs(
    pred: SubtitleMaskDoc,
    *,
    case_id: str = "ad_hoc",
    gt_mask_path: Path | None = None,
    iou_threshold: float = 0.5,
    max_false_positive_rate: float = 0.05,
) -> AtomEvalResult:
    """Evaluate Atom 07A subtitle detection F1/IoU, OCR CER, and non-subtitle (logo/title) FP."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    pred_subs = [e for e in pred.events if e.category == "subtitle"]
    metrics.append(
        MetricItem(
            name="detected_subtitle_events",
            value=len(pred_subs),
            status=CheckStatus.PASS,
        )
    )
    if pred.watermark_checked:
        pred_wms = [e for e in pred.events if e.category == "watermark"]
        metrics.append(
            MetricItem(
                name="detected_watermark_events",
                value=len(pred_wms),
                status=CheckStatus.PASS,
            )
        )

    if gt_mask_path is None or not gt_mask_path.exists():
        return AtomEvalResult(
            atom="detect_subs",
            provider=pred.provider,
            status=CheckStatus.PASS,
            used_ground_truth=False,
            metrics=metrics,
            elapsed_sec=pred.elapsed_sec,
        )

    gt = SubtitleMaskDoc.model_validate_json(gt_mask_path.read_text(encoding="utf-8"))
    gt_subs = [e for e in gt.events if e.category == "subtitle"]
    gt_distractors = [e for e in gt.events if e.category in {"logo", "title", "scene"}]

    matched_gt: set[int] = set()
    matched_ious: list[float] = []
    ocr_cers: list[float] = []
    distractor_hits = 0

    for pe in pred_subs:
        # Check if prediction erroneously covers a logo / title / scene distractor
        for dist in gt_distractors:
            if (
                _temporal_iou(pe.start_sec, pe.end_sec, dist.start_sec, dist.end_sec) > 0.1
                and compute_bbox_iou(pe.bbox, dist.bbox) >= 0.3
            ):
                distractor_hits += 1
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="detect_subs",
                        location=f"{pe.event_id} ({pe.start_sec:.1f}s-{pe.end_sec:.1f}s)",
                        reason=f"False positive on {dist.category} region ('{dist.text}')",
                        severity=CheckStatus.WARN,
                    )
                )
                break

        best_idx = -1
        best_score = 0.0
        best_biou = 0.0
        for g_idx, ge in enumerate(gt_subs):
            if g_idx in matched_gt:
                continue
            tiou = _temporal_iou(pe.start_sec, pe.end_sec, ge.start_sec, ge.end_sec)
            biou = compute_bbox_iou(pe.bbox, ge.bbox)
            if tiou >= 0.3 and biou >= iou_threshold:
                score = 0.5 * tiou + 0.5 * biou
                if score > best_score:
                    best_score = score
                    best_idx = g_idx
                    best_biou = biou
        if best_idx >= 0:
            matched_gt.add(best_idx)
            matched_ious.append(best_biou)
            if gt_subs[best_idx].text.strip():
                ocr_cers.append(compute_cer_mixed(pe.text, gt_subs[best_idx].text))

    tp = len(matched_gt)
    precision = tp / len(pred_subs) if pred_subs else (1.0 if not gt_subs else 0.0)
    recall = tp / len(gt_subs) if gt_subs else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    fp_distractor_rate = distractor_hits / max(1, len(pred_subs))

    metrics.extend(
        [
            MetricItem(
                name="detect_f1",
                value=round(f1, 4),
                threshold=">= 0.85",
                higher_is_better=True,
                status=CheckStatus.PASS if f1 >= 0.85 else CheckStatus.WARN,
            ),
            MetricItem(
                name="detect_mean_iou",
                value=round(mean_iou, 4),
                threshold=">= 0.65",
                higher_is_better=True,
                status=CheckStatus.PASS if mean_iou >= 0.65 else CheckStatus.WARN,
            ),
            MetricItem(
                name="non_subtitle_fp_rate",
                value=round(fp_distractor_rate, 4),
                threshold=f"<= {max_false_positive_rate}",
                higher_is_better=False,
                status=(
                    CheckStatus.PASS
                    if fp_distractor_rate <= max_false_positive_rate
                    else CheckStatus.FAIL
                ),
            ),
        ]
    )
    if ocr_cers:
        mean_cer = round(float(np.mean(ocr_cers)), 4)
        metrics.append(
            MetricItem(
                name="subtitle_ocr_cer",
                value=mean_cer,
                threshold="<= 0.08",
                higher_is_better=False,
                status=CheckStatus.PASS if mean_cer <= 0.08 else CheckStatus.WARN,
            )
        )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="detect_subs",
        provider=pred.provider,
        status=overall,
        used_ground_truth=True,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=pred.elapsed_sec,
    )


def compute_vmaf_score(distorted_video: Path, reference_video: Path) -> float | None:
    """Compute Netflix VMAF (0-100) using `ffmpeg-full`'s built-in `libvmaf` filter."""
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "vmaf.json"
        log_escaped = str(log_path).replace("\\", "/").replace(":", r"\:")
        proc = subprocess.run(
            [
                resolve_ffmpeg(),
                "-v",
                "error",
                "-i",
                str(distorted_video),
                "-i",
                str(reference_video),
                "-lavfi",
                f"[0:v][1:v]libvmaf=log_fmt=json:log_path='{log_escaped}':n_subsample=4",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not log_path.exists():
            # Fallback: parse VMAF score from stderr if JSON wasn't written
            m = re.search(r"VMAF score:\s*([0-9.]+)", proc.stderr)
            return float(m.group(1)) if m else None
        data = json.loads(log_path.read_text(encoding="utf-8"))
        pooled = data.get("pooled_metrics", {}).get("vmaf", {})
        if "mean" in pooled:
            return float(pooled["mean"])
        frames = data.get("frames", [])
        scores = [f["metrics"]["vmaf"] for f in frames if "vmaf" in f.get("metrics", {})]
        return float(np.mean(scores)) if scores else None


def _sample_video_rgb_frames(
    video_path: Path,
    *,
    width: int,
    height: int,
    sample_fps: float = 2.0,
    max_frames: int = 60,
) -> np.ndarray:
    """Decode sampled RGB24 frames as `(N, H, W, 3)` uint8 numpy array via FFmpeg pipe."""
    proc = subprocess.run(
        [
            resolve_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps},scale={width}:{height}",
            "-frames:v",
            str(max_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Frame sampling failed for {video_path}: {proc.stderr.decode()[:300]}")
    frame_bytes = width * height * 3
    n = len(proc.stdout) // frame_bytes
    if n == 0:
        return np.empty((0, height, width, 3), dtype=np.uint8)
    return np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8).reshape(
        n, height, width, 3
    )


def _psnr_from_mse(mse: float) -> float:
    if mse <= 1e-10:
        return 100.0  # Represent lossless / identical pixels cleanly as 100 dB cap
    return float(10.0 * np.log10((255.0**2) / mse))


def compute_region_video_metrics(
    erased_video: Path,
    clean_video: Path,
    mask_doc: SubtitleMaskDoc,
    *,
    input_video: Path | None = None,
    sample_fps: float = 2.0,
) -> dict[str, float]:
    """Compute mask-region PSNR (vs clean), non-mask PSNR (vs input), and mask temporal flicker."""
    w, h = mask_doc.width, mask_doc.height
    erased_frames = _sample_video_rgb_frames(erased_video, width=w, height=h, sample_fps=sample_fps)
    clean_frames = _sample_video_rgb_frames(clean_video, width=w, height=h, sample_fps=sample_fps)
    non_mask_ref_frames = (
        _sample_video_rgb_frames(input_video, width=w, height=h, sample_fps=sample_fps)
        if (input_video is not None and input_video.exists())
        else clean_frames
    )
    n = min(len(erased_frames), len(clean_frames), len(non_mask_ref_frames))
    if n == 0:
        return {"mask_psnr_db": 0.0, "non_mask_psnr_db": 0.0, "mask_flicker_ratio": 9.99}

    erased_f = erased_frames[:n].astype(np.float32)
    clean_f = clean_frames[:n].astype(np.float32)
    ref_non_mask_f = non_mask_ref_frames[:n].astype(np.float32)

    sub_events = [e for e in mask_doc.events if e.category in {"subtitle", "watermark"}]
    distractor_events = [e for e in mask_doc.events if e.category in {"logo", "title", "scene"}]
    mask_sq_errs: list[float] = []
    non_mask_sq_errs: list[float] = []
    erased_temp_diffs: list[float] = []
    clean_temp_diffs: list[float] = []

    union_mask = np.zeros((h, w), dtype=bool)
    for ev in sub_events:
        y1, y2 = max(0, ev.bbox.y1), min(h, ev.bbox.y2)
        x1, x2 = max(0, ev.bbox.x1), min(w, ev.bbox.x2)
        union_mask[y1:y2, x1:x2] = True

    if not np.any(union_mask):
        # Fallback bottom 20% strip if no mask events exist
        union_mask[int(h * 0.8) :, :] = True

    # If no input_video was supplied, exclude protected logo/title regions when comparing vs clean
    exclude_distractors = np.zeros((h, w), dtype=bool)
    if input_video is None or not input_video.exists():
        for ev in distractor_events:
            exclude_distractors[
                max(0, ev.bbox.y1) : min(h, ev.bbox.y2), max(0, ev.bbox.x1) : min(w, ev.bbox.x2)
            ] = True

    from scipy.ndimage import binary_dilation

    for i in range(n):
        t_sec = i / sample_fps
        frame_mask = np.zeros((h, w), dtype=bool)
        for ev in sub_events:
            if ev.start_sec <= t_sec <= ev.end_sec:
                frame_mask[
                    max(0, ev.bbox.y1) : min(h, ev.bbox.y2), max(0, ev.bbox.x1) : min(w, ev.bbox.x2)
                ] = True
        active_mask = frame_mask if np.any(frame_mask) else union_mask
        diff_sq_clean = (erased_f[i] - clean_f[i]) ** 2
        mask_sq_errs.append(float(diff_sq_clean[active_mask].mean()))
        # Exclude a small 8px feather/halo ring around the subtitle box from non-mask check
        halo_mask = binary_dilation(active_mask, iterations=8)
        non_mask_region = (~halo_mask) & (~exclude_distractors)
        if np.any(non_mask_region):
            diff_sq_non_mask = (erased_f[i] - ref_non_mask_f[i]) ** 2
            non_mask_sq_errs.append(float(diff_sq_non_mask[non_mask_region].mean()))
        if i > 0:
            erased_temp_diffs.append(
                float(np.abs(erased_f[i][union_mask] - erased_f[i - 1][union_mask]).mean())
            )
            clean_temp_diffs.append(
                float(np.abs(clean_f[i][union_mask] - clean_f[i - 1][union_mask]).mean())
            )

    mask_psnr = _psnr_from_mse(float(np.mean(mask_sq_errs)))
    non_mask_psnr = _psnr_from_mse(float(np.mean(non_mask_sq_errs))) if non_mask_sq_errs else 100.0
    if erased_temp_diffs and clean_temp_diffs:
        flicker_ratio = float(
            (np.mean(erased_temp_diffs) + 0.5) / (np.mean(clean_temp_diffs) + 0.5)
        )
    else:
        flicker_ratio = 1.0

    return {
        "mask_psnr_db": round(mask_psnr, 2),
        "non_mask_psnr_db": round(non_mask_psnr, 2),
        "mask_flicker_ratio": round(flicker_ratio, 3),
    }


def evaluate_erase(
    result: EraseResult,
    *,
    case_id: str = "ad_hoc",
    gt_clean_video_path: Path | None = None,
    gt_mask_path: Path | None = None,
    min_mask_psnr_db: float = 28.0,
    min_non_mask_psnr_db: float = 42.0,
    min_vmaf: float = 88.0,
    max_flicker_ratio: float = 1.35,
) -> AtomEvalResult:
    """Evaluate Atom 07B hard-subtitle erasure against clean_video GT (PSNR, VMAF, flicker)."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    erased_p = Path(result.clean_video_path)
    if not erased_p.exists() or erased_p.stat().st_size == 0:
        return AtomEvalResult(
            atom="erase",
            provider=result.provider,
            status=CheckStatus.FAIL,
            metrics=[MetricItem(name="erased_video_present", value=False, status=CheckStatus.FAIL)],
            elapsed_sec=result.elapsed_sec,
            estimated_cost_cny=result.estimated_cost_cny,
        )

    used_gt = False
    if gt_clean_video_path is not None and gt_clean_video_path.exists():
        used_gt = True
        vmaf = compute_vmaf_score(erased_p, gt_clean_video_path)
        if vmaf is not None:
            vmaf_r = round(vmaf, 2)
            vmaf_st = CheckStatus.PASS if vmaf_r >= min_vmaf else CheckStatus.WARN
            metrics.append(
                MetricItem(
                    name="vmaf_score",
                    value=vmaf_r,
                    threshold=f">= {min_vmaf}",
                    higher_is_better=True,
                    status=vmaf_st,
                )
            )

        mask_source = (
            gt_mask_path if (gt_mask_path and gt_mask_path.exists()) else Path(result.mask_doc_path)
        )
        if mask_source.exists():
            mask_doc = SubtitleMaskDoc.model_validate_json(mask_source.read_text(encoding="utf-8"))
            in_vid = Path(result.input_video_path) if result.input_video_path else None
            reg = compute_region_video_metrics(
                erased_p, gt_clean_video_path, mask_doc, input_video=in_vid
            )
            m_psnr = reg["mask_psnr_db"]
            nm_psnr = reg["non_mask_psnr_db"]
            flicker = reg["mask_flicker_ratio"]

            metrics.extend(
                [
                    MetricItem(
                        name="mask_region_psnr_db",
                        value=m_psnr,
                        unit="dB",
                        threshold=f">= {min_mask_psnr_db} dB",
                        higher_is_better=True,
                        status=CheckStatus.PASS if m_psnr >= min_mask_psnr_db else CheckStatus.WARN,
                    ),
                    MetricItem(
                        name="non_mask_psnr_db",
                        value=nm_psnr,
                        unit="dB",
                        threshold=f">= {min_non_mask_psnr_db} dB",
                        higher_is_better=True,
                        status=(
                            CheckStatus.PASS
                            if nm_psnr >= min_non_mask_psnr_db
                            else CheckStatus.FAIL
                        ),
                    ),
                    MetricItem(
                        name="mask_temporal_flicker_ratio",
                        value=flicker,
                        threshold=f"<= {max_flicker_ratio}",
                        higher_is_better=False,
                        status=(
                            CheckStatus.PASS if flicker <= max_flicker_ratio else CheckStatus.WARN
                        ),
                    ),
                ]
            )
            if nm_psnr < min_non_mask_psnr_db:
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="erase",
                        location="non_mask_area",
                        reason=(
                            f"Non-subtitle pixels degraded "
                            f"(PSNR={nm_psnr} dB < {min_non_mask_psnr_db} dB)"
                        ),
                        severity=CheckStatus.FAIL,
                        artifact_path=str(erased_p),
                    )
                )
            if flicker > max_flicker_ratio:
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="erase",
                        location="temporal_stability",
                        reason=f"High temporal flicker ratio {flicker} > {max_flicker_ratio}",
                        severity=CheckStatus.WARN,
                        artifact_path=str(erased_p),
                    )
                )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="erase",
        provider=f"{result.provider}:{result.mode}",
        status=overall,
        used_ground_truth=used_gt,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=result.elapsed_sec,
        estimated_cost_cny=result.estimated_cost_cny,
    )
