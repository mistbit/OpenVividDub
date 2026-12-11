"""Pluggable hard-subtitle detectors and video erasers for Atom 07 (`detect_subs` & `erase`).

Detectors:
- `apple_vision`: macOS Apple Neural Engine / GPU via native Vision framework (3-5x faster on Mac).
- `rapidocr`: Cross-platform CPU ONNX RapidOCR fallback.
- `auto`: Automatically uses `apple_vision` on macOS when available, else `rapidocr`.

Erasers:
- `fast_opencv`: Ultra-fast CPU (shot-wide static borrow + tight per-line/stroke mask + ROI Telea).
- `lama_mps`: Balanced neural GPU eraser (static borrow + batched ROI Big-LaMa, Apache-2.0).
- `propainter_mps`: Cinema-grade video neural eraser (static borrow + pure-MPS ROI ProPainter).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from open_vivid_dub.providers.base import BaseSubDetector, BaseSubEraser, ProviderRegistry
from open_vivid_dub.providers.erase_neural import (
    LaMaMPSSubEraser,
    ProPainterMPSSubEraser,
    _StreamingROISubEraser,
    border_ring_mad,
)
from open_vivid_dub.providers.erase_vision import (
    AppleVisionOCRClient,
    is_apple_vision_available,
)
from open_vivid_dub.schemas import BBox, SubtitleMaskDoc, SubtitleMaskEvent


@dataclass(slots=True)
class RawOCRBox:
    """Single OCR detection box (or grouped multi-line subtitle candidate) on one frame."""

    bbox: BBox
    text: str
    confidence: float
    line_bboxes: list[BBox] = field(default_factory=list)


def _is_cjk_or_fullwidth(ch: str) -> bool:
    return (
        "\u4e00" <= ch <= "\u9fff"
        or "\u3000" <= ch <= "\u303f"
        or "\uff00" <= ch <= "\uffef"
    )


def _join_ocr_fragments(fragments: list[str]) -> str:
    """Join OCR text fragments cleanly (no space for CJK, space-separated for Latin)."""
    out = ""
    for frag in fragments:
        clean = frag.strip()
        if not clean:
            continue
        if not out:
            out = clean
            continue
        if (
            _is_cjk_or_fullwidth(out[-1])
            or _is_cjk_or_fullwidth(clean[0])
            or clean[0] in ".,!?;:)]}"
        ):
            out += clean
        else:
            out += " " + clean
    return out


def _normalized_chars(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def text_similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in `[0, 1]` over alphanumeric/CJK characters."""
    sa, sb = _normalized_chars(a), _normalized_chars(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    m, n = len(sa), len(sb)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ca = sa[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ca == sb[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(1.0 - dp[n] / max(m, n))


def _bbox_iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return float(inter / max(1, union))


def _union_bboxes(
    boxes: list[BBox], width: int, height: int, pad_x: int = 0, pad_y: int = 0
) -> BBox:
    x1 = max(0, min(b.x1 for b in boxes) - pad_x)
    y1 = max(0, min(b.y1 for b in boxes) - pad_y)
    x2 = min(width, max(b.x2 for b in boxes) + pad_x)
    y2 = min(height, max(b.y2 for b in boxes) + pad_y)
    return BBox(x1=x1, y1=y1, x2=max(x1 + 1, x2), y2=max(y1 + 1, y2))


def _consensus_bbox(boxes: list[BBox], width: int, height: int) -> BBox:
    """Outlier-robust percentile bounding box so a 1-frame scene glitch never bloats an event."""
    if len(boxes) < 3:
        return _union_bboxes(boxes, width, height)
    x1 = max(0, int(round(float(np.percentile([b.x1 for b in boxes], 15)))))
    y1 = max(0, int(round(float(np.percentile([b.y1 for b in boxes], 15)))))
    x2 = min(width, int(round(float(np.percentile([b.x2 for b in boxes], 85)))))
    y2 = min(height, int(round(float(np.percentile([b.y2 for b in boxes], 85)))))
    return BBox(x1=x1, y1=y1, x2=max(x1 + 1, x2), y2=max(y1 + 1, y2))


def classify_text_region(
    bbox: BBox,
    width: int,
    height: int,
    *,
    duration_ratio: float = 0.0,
    total_duration_sec: float = 0.0,
) -> Literal["subtitle", "title", "logo", "scene"]:
    """Classify a detected text region into `subtitle`, `title`, `logo`, or `scene`."""
    xc = 0.5 * (bbox.x1 + bbox.x2) / max(1, width)
    yc = 0.5 * (bbox.y1 + bbox.y2) / max(1, height)

    # Top corners are watermarks / channel logos
    if yc <= 0.24 and (xc <= 0.30 or xc >= 0.70):
        return "logo"
    # Upper banner / episode title card
    if yc <= 0.34 and 0.18 <= xc <= 0.82:
        return "title"
    # Bottom corners with tiny persistent text are watermarks
    if yc >= 0.84 and (xc <= 0.18 or xc >= 0.82) and bbox.width < 0.28 * width:
        return "logo"

    # Standard subtitle zone: lower half, roughly horizontally centered
    if yc >= 0.52 and 0.15 <= xc <= 0.85:
        if total_duration_sec >= 20.0 and duration_ratio >= 0.75:
            return "scene"
        return "subtitle"

    return "scene"


def infer_subtitle_band_prior(
    all_frame_boxes: list[tuple[int, list[RawOCRBox]]],
    width: int,
    height: int,
    *,
    min_confidence: float = 0.50,
) -> tuple[float, float, float] | None:
    """Infer video-wide subtitle Y-band `(band_y_min, band_y_max, median_line_h)` in pixels.

    Uses only the bottom-most valid text box per sampled frame so mid-screen PPT tables or
    speaker titles cannot hijack the subtitle baseline prior.
    """
    max_line_h_ratio = 0.18 if height < 360 else 0.135
    y2_vals: list[float] = []
    h_vals: list[float] = []

    for _, boxes in all_frame_boxes:
        cands: list[RawOCRBox] = []
        for item in boxes:
            if item.confidence < min_confidence or not item.text.strip():
                continue
            if classify_text_region(item.bbox, width, height) != "subtitle":
                continue
            yc = 0.5 * (item.bbox.y1 + item.bbox.y2) / max(1, height)
            lh = item.bbox.height / max(1, height)
            if yc >= 0.58 and 0.018 <= lh <= max_line_h_ratio:
                cands.append(item)
        if not cands:
            continue
        cands.sort(key=lambda r: r.bbox.y2, reverse=True)
        bottom_ref = cands[0]
        y2_vals.append(bottom_ref.bbox.y2 / max(1, height))
        h_vals.append(bottom_ref.bbox.height / max(1, height))

    if len(y2_vals) < 4:
        return None

    arr_y2 = np.array(y2_vals, dtype=np.float32)
    bins = np.linspace(0.55, 1.01, 24)
    hist, edges = np.histogram(arr_y2, bins=bins)
    best_bin = int(np.argmax(hist))
    mode_y2 = float(0.5 * (edges[best_bin] + edges[best_bin + 1]))

    near_mask = np.abs(arr_y2 - mode_y2) <= 0.08
    arr_h = np.array(h_vals, dtype=np.float32)
    med_h = float(np.median(arr_h[near_mask])) if np.any(near_mask) else float(np.median(arr_h))

    band_y_max = min(1.0, mode_y2 + max(0.035, 0.60 * med_h))
    band_y_min = max(0.52, mode_y2 - max(0.16, 3.60 * med_h))
    return (band_y_min * height, band_y_max * height, med_h * height)


def group_frame_ocr_boxes(
    boxes: list[RawOCRBox],
    width: int,
    height: int,
    *,
    band_prior: tuple[float, float, float] | None = None,
    min_confidence: float = 0.50,
    pad_x: int | None = None,
    pad_y: int | None = None,
) -> tuple[RawOCRBox | None, list[RawOCRBox]]:
    """Group multi-line subtitle detections with bottom-band priority and per-line tight boxes."""
    sub_lines: list[RawOCRBox] = []
    other_boxes: list[RawOCRBox] = []
    max_single_line_h = max(48.0, 0.135 * height)

    for item in boxes:
        if item.confidence < min_confidence or not item.text.strip():
            continue
        cat = classify_text_region(item.bbox, width, height)
        if cat != "subtitle":
            other_boxes.append(item)
            continue
        # Reject giant opening-cover headlines (> 13.5% frame height on 720p+ video)
        if item.bbox.height > max_single_line_h:
            other_boxes.append(item)
            continue
        if band_prior is not None:
            by_min, by_max, med_h = band_prior
            yc = 0.5 * (item.bbox.y1 + item.bbox.y2)
            if not (by_min <= yc <= by_max):
                other_boxes.append(item)
                continue
            if not (0.55 * med_h <= item.bbox.height <= 1.65 * med_h):
                other_boxes.append(item)
                continue
        sub_lines.append(item)

    if not sub_lines:
        return None, other_boxes

    # Sort top-to-bottom then left-to-right and cluster lines with matching height & tight gap
    sub_lines.sort(key=lambda r: (r.bbox.y1, r.bbox.x1))
    ref_h = (
        band_prior[2]
        if band_prior is not None
        else float(np.median([r.bbox.height for r in sub_lines]))
    )
    max_vgap = min(max(24.0, ref_h * 0.95), 0.065 * height)
    max_cluster_h = min(0.24 * height, max(120.0, ref_h * 3.6)) if height >= 360 else 0.45 * height

    clusters: list[list[RawOCRBox]] = [[sub_lines[0]]]
    for item in sub_lines[1:]:
        cl = clusters[-1]
        prev_y2 = max(r.bbox.y2 for r in cl)
        cl_h = float(np.median([r.bbox.height for r in cl]))
        same_line = abs(item.bbox.y1 - cl[-1].bbox.y1) <= 0.45 * max(1.0, cl_h)
        h_ratio = item.bbox.height / max(1.0, cl_h)
        if (same_line or (item.bbox.y1 - prev_y2 <= max_vgap)) and (0.60 <= h_ratio <= 1.60):
            cand_y1 = min(min(r.bbox.y1 for r in cl), item.bbox.y1)
            cand_y2 = max(prev_y2, item.bbox.y2)
            if (cand_y2 - cand_y1) <= max_cluster_h:
                cl.append(item)
                continue
        clusters.append([item])

    # Prioritize cluster closest to bottom subtitle band (NOT longest mid-screen PPT text)
    def _cluster_rank(cl: list[RawOCRBox]) -> tuple[float, float]:
        max_y2 = float(max(r.bbox.y2 for r in cl))
        if band_prior is not None:
            _, by_max, med_h = band_prior
            target_y2 = by_max - 0.5 * med_h
            return (-abs(max_y2 - target_y2), max_y2)
        return (max_y2, float(sum(len(r.text.strip()) for r in cl)))

    primary = max(clusters, key=_cluster_rank)
    for cl in clusters:
        if cl is not primary:
            other_boxes.extend(cl)

    # Merge boxes on the SAME horizontal row while keeping stacked lines distinct for tight masks
    primary.sort(key=lambda r: (r.bbox.y1, r.bbox.x1))
    rows: list[list[RawOCRBox]] = [[primary[0]]]
    for item in primary[1:]:
        cur_yc = float(np.mean([0.5 * (r.bbox.y1 + r.bbox.y2) for r in rows[-1]]))
        cur_h = float(np.mean([r.bbox.height for r in rows[-1]]))
        item_yc = 0.5 * (item.bbox.y1 + item.bbox.y2)
        if abs(item_yc - cur_yc) <= 0.45 * max(cur_h, float(item.bbox.height)):
            rows[-1].append(item)
        else:
            rows.append([item])

    px = pad_x if pad_x is not None else max(4, int(round(0.008 * width)))
    py = pad_y if pad_y is not None else max(3, int(round(0.006 * height)))
    line_bboxes = [
        _union_bboxes([r.bbox for r in row], width, height, pad_x=px, pad_y=py) for row in rows
    ]
    merged_bbox = _union_bboxes(line_bboxes, width, height, pad_x=0, pad_y=0)
    merged_text = _join_ocr_fragments(
        [r.text for row in rows for r in sorted(row, key=lambda x: x.bbox.x1)]
    )
    mean_conf = round(float(np.mean([r.confidence for r in primary])), 4)
    return (
        RawOCRBox(
            bbox=merged_bbox,
            text=merged_text,
            confidence=mean_conf,
            line_bboxes=line_bboxes,
        ),
        other_boxes,
    )


class _BaseOCRSubDetector(BaseSubDetector):
    """Shared 2-stage hard-subtitle detector: global band prior, per-line masks & exact edges."""

    def __init__(
        self,
        *,
        sample_fps: float = 1.0,
        min_confidence: float = 0.50,
        min_subtitle_duration_sec: float = 0.25,
        refine_boundaries: bool = True,
        max_refine_steps: int = 6,
        ocr_fn: Any | None = None,
    ) -> None:
        self.sample_fps = max(0.5, sample_fps)
        self.min_confidence = min_confidence
        self.min_subtitle_duration_sec = min_subtitle_duration_sec
        self.refine_boundaries = refine_boundaries
        self.max_refine_steps = max(2, max_refine_steps)
        self._ocr_fn = ocr_fn

    def _downscale_limit_px(self) -> int | None:
        return 800

    def _invoke_backend_ocr(self, img_bgr: np.ndarray) -> list[Any]:
        raise NotImplementedError

    def _close_backend(self) -> None:
        """Optional resource cleanup hook."""

    def _run_ocr_on_image(
        self,
        img_bgr: np.ndarray,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        frame_w: int,
        frame_h: int,
    ) -> list[RawOCRBox]:
        scale = 1.0
        ocr_img = img_bgr
        ih, iw = img_bgr.shape[:2]
        limit_px = self._downscale_limit_px()
        if self._ocr_fn is None and limit_px is not None and iw > limit_px:
            scale = float(limit_px) / float(iw)
            ocr_img = cv2.resize(
                img_bgr,
                (limit_px, max(16, int(round(ih * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        if self._ocr_fn is not None:
            raw_res = self._ocr_fn(ocr_img)
        else:
            raw_res = self._invoke_backend_ocr(ocr_img)

        inv_scale = 1.0 / scale
        out: list[RawOCRBox] = []
        for entry in raw_res or []:
            poly, txt, score = entry
            xs = [int(round(p[0] * inv_scale)) + offset_x for p in poly]
            ys = [int(round(p[1] * inv_scale)) + offset_y for p in poly]
            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = min(frame_w, max(xs))
            y2 = min(frame_h, max(ys))
            if x2 <= x1 or y2 <= y1:
                continue
            out.append(
                RawOCRBox(
                    bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    text=str(txt).strip(),
                    confidence=float(score),
                )
            )
        return out

    def _detect_subtitle_at_frame(
        self,
        cap: cv2.VideoCapture,
        frame_idx: int,
        *,
        width: int,
        height: int,
        crop_y0: int,
        crop_y1: int,
        roi: BBox | None,
        band_prior: tuple[float, float, float] | None,
    ) -> RawOCRBox | None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        if roi is not None:
            crop = frame[roi.y1 : roi.y2, roi.x1 : roi.x2]
            ox, oy = roi.x1, roi.y1
        else:
            crop = frame[crop_y0:crop_y1, 0:width]
            ox, oy = 0, crop_y0
        boxes = self._run_ocr_on_image(
            crop, offset_x=ox, offset_y=oy, frame_w=width, frame_h=height
        )
        sub_box, _ = group_frame_ocr_boxes(
            boxes,
            width,
            height,
            band_prior=band_prior,
            min_confidence=self.min_confidence,
        )
        return sub_box

    def _refine_transition_frame(
        self,
        cap: cv2.VideoCapture,
        lo: int,
        hi: int,
        *,
        target_text: str,
        find_onset: bool,
        width: int,
        height: int,
        crop_y0: int,
        crop_y1: int,
        roi: BBox | None,
        band_prior: tuple[float, float, float] | None,
    ) -> int:
        """Binary-search exact onset/offset frame within `[lo, hi]` with conservative coverage."""
        left, right = lo, hi
        steps = 0
        while right - left > 1 and steps < self.max_refine_steps:
            mid = (left + right) // 2
            det = self._detect_subtitle_at_frame(
                cap,
                mid,
                width=width,
                height=height,
                crop_y0=crop_y0,
                crop_y1=crop_y1,
                roi=roi,
                band_prior=band_prior,
            )
            matches = det is not None and text_similarity(det.text, target_text) >= 0.65
            if find_onset:
                if matches:
                    right = mid
                else:
                    left = mid
            else:
                if matches:
                    left = mid
                else:
                    right = mid
            steps += 1
        if find_onset:
            return right
        # Cover right - 1 so trailing subtitle never flashes on transition frames
        return max(left, right - 1)

    def detect(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        roi: BBox | None = None,
    ) -> SubtitleMaskDoc:
        t0 = time.perf_counter()
        vpath = video_path.resolve()
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for subtitle detection: {vpath}")

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total_dur = total_frames / max(1.0, fps)

            step = max(1, int(round(fps / self.sample_fps)))
            crop_y0 = int(round(height * 0.48))
            full_frame_stride = max(1, int(round(self.sample_fps * 3.0)))

            sample_indices = list(range(0, max(1, total_frames), step))
            if total_frames > 1 and sample_indices[-1] != total_frames - 1:
                sample_indices.append(total_frames - 1)
            sample_set = set(sample_indices)

            # Stage 1: Sequential scan (avoiding expensive H.264 backward seeks)
            raw_samples: list[tuple[int, list[RawOCRBox]]] = []
            prev_sub_gray: np.ndarray | None = None
            prev_boxes: list[RawOCRBox] = []

            s_i = 0
            cur_f = 0
            max_target_f = sample_indices[-1] if sample_indices else 0
            while cur_f <= max_target_f:
                if not cap.grab():
                    break
                if cur_f not in sample_set:
                    cur_f += 1
                    continue
                ok, frame = cap.retrieve()
                fidx = cur_f
                cur_f += 1
                if not ok or frame is None:
                    raw_samples.append((fidx, []))
                    s_i += 1
                    continue

                run_full = roi is None and (s_i % full_frame_stride == 0)
                s_i += 1
                if roi is not None:
                    sub_crop = frame[roi.y1 : roi.y2, roi.x1 : roi.x2]
                    ox, oy = roi.x1, roi.y1
                else:
                    sub_crop = frame[crop_y0:height, 0:width]
                    ox, oy = 0, crop_y0

                sub_gray = cv2.cvtColor(sub_crop, cv2.COLOR_BGR2GRAY)
                if (
                    not run_full
                    and prev_sub_gray is not None
                    and sub_gray.shape == prev_sub_gray.shape
                ):
                    diff = cv2.absdiff(sub_gray, prev_sub_gray)
                    if float(np.mean(diff)) < 1.8 and float(np.percentile(diff, 95)) < 6.0:
                        raw_samples.append((fidx, prev_boxes))
                        continue

                if run_full:
                    boxes = self._run_ocr_on_image(frame, frame_w=width, frame_h=height)
                else:
                    boxes = self._run_ocr_on_image(
                        sub_crop, offset_x=ox, offset_y=oy, frame_w=width, frame_h=height
                    )
                raw_samples.append((fidx, boxes))
                prev_sub_gray = sub_gray
                prev_boxes = boxes

            # Stage 2: Infer global subtitle Y-band & font-height prior across entire video
            band_prior = (
                infer_subtitle_band_prior(
                    raw_samples, width, height, min_confidence=self.min_confidence
                )
                if roi is None
                else None
            )

            # Use tight locked subtitle band during refinement for real OCR backends
            if band_prior is not None and self._ocr_fn is None:
                refine_y0 = max(crop_y0, int(round(band_prior[0] - 24.0)))
                refine_y1 = min(height, int(round(band_prior[1] + 24.0)))
            else:
                refine_y0, refine_y1 = crop_y0, height

            sampled_subs: list[tuple[int, RawOCRBox | None]] = []
            distractor_tracks: list[dict[str, Any]] = []
            max_dist_gap_frames = max(step * 4, int(round(fps * 6.0)))

            for fidx, boxes in raw_samples:
                sub_det, others = group_frame_ocr_boxes(
                    boxes,
                    width,
                    height,
                    band_prior=band_prior,
                    min_confidence=self.min_confidence,
                )
                sampled_subs.append((fidx, sub_det))

                # Track non-subtitle distractors with strict temporal AND text continuity
                for ob in others:
                    matched_track = None
                    for tr in reversed(distractor_tracks):
                        if fidx - int(tr["end_frame"]) > max_dist_gap_frames:
                            continue
                        sim = text_similarity(tr["text"], ob.text)
                        iou = _bbox_iou(tr["bbox"], ob.bbox)
                        if (iou >= 0.35 and sim >= 0.55) or (
                            sim >= 0.75 and abs(tr["bbox"].y1 - ob.bbox.y1) < 0.08 * height
                        ):
                            matched_track = tr
                            break
                    if matched_track is not None:
                        matched_track["end_frame"] = fidx
                        matched_track["bboxes"].append(ob.bbox)
                        matched_track["texts"].append(ob.text)
                        matched_track["confs"].append(ob.confidence)
                    else:
                        distractor_tracks.append(
                            {
                                "start_frame": fidx,
                                "end_frame": fidx,
                                "bbox": ob.bbox,
                                "bboxes": [ob.bbox],
                                "text": ob.text,
                                "texts": [ob.text],
                                "confs": [ob.confidence],
                            }
                        )

            # Group contiguous subtitle samples into SubtitleMaskEvents
            raw_sub_groups: list[dict[str, Any]] = []
            for idx_s, (fidx, det) in enumerate(sampled_subs):
                if det is None:
                    continue
                if raw_sub_groups:
                    last = raw_sub_groups[-1]
                    gap_samples = idx_s - last["last_sample_pos"]
                    if gap_samples <= 2 and text_similarity(last["seed_text"], det.text) >= 0.65:
                        last["end_frame"] = fidx
                        last["last_sample_pos"] = idx_s
                        last["bboxes"].append(det.bbox)
                        last["line_sets"].append(det.line_bboxes or [det.bbox])
                        last["texts"].append(det.text)
                        last["confs"].append(det.confidence)
                        continue
                raw_sub_groups.append(
                    {
                        "start_frame": fidx,
                        "end_frame": fidx,
                        "first_sample_pos": idx_s,
                        "last_sample_pos": idx_s,
                        "seed_text": det.text,
                        "bboxes": [det.bbox],
                        "line_sets": [det.line_bboxes or [det.bbox]],
                        "texts": [det.text],
                        "confs": [det.confidence],
                    }
                )

            events: list[SubtitleMaskEvent] = []

            # Emit protected distractor events (logos / titles / scene)
            for d_i, tr in enumerate(distractor_tracks, start=1):
                sf = int(tr["start_frame"])
                ef = min(max(sf + 1, total_frames - 1), int(tr["end_frame"]) + step)
                dur_ratio = (ef - sf) / max(1.0, float(total_frames))
                merged_box = _union_bboxes(tr["bboxes"], width, height, pad_x=4, pad_y=4)
                cat = classify_text_region(
                    merged_box,
                    width,
                    height,
                    duration_ratio=dur_ratio,
                    total_duration_sec=total_dur,
                )
                if cat == "subtitle":
                    cat = "scene"
                consensus_txt = Counter(tr["texts"]).most_common(1)[0][0]
                events.append(
                    SubtitleMaskEvent(
                        event_id=f"{cat}_{d_i:04d}",
                        start_sec=round(sf / fps, 3),
                        end_sec=round(max(sf + 1, ef) / fps, 3),
                        start_frame=sf,
                        end_frame=max(sf + 1, ef),
                        bbox=merged_box,
                        text=consensus_txt,
                        category=cat,
                        confidence=round(float(np.mean(tr["confs"])), 4),
                    )
                )

            # Refine subtitle boundaries & emit subtitle events with per-line tight boxes
            sub_counter = 0
            for grp in raw_sub_groups:
                consensus_txt = Counter(grp["texts"]).most_common(1)[0][0]
                sf = int(grp["start_frame"])
                ef = int(grp["end_frame"])

                if self.refine_boundaries:
                    pos0 = grp["first_sample_pos"]
                    if pos0 > 0:
                        prev_f = sampled_subs[pos0 - 1][0]
                        sf = self._refine_transition_frame(
                            cap,
                            prev_f,
                            sf,
                            target_text=consensus_txt,
                            find_onset=True,
                            width=width,
                            height=height,
                            crop_y0=refine_y0,
                            crop_y1=refine_y1,
                            roi=roi,
                            band_prior=band_prior,
                        )
                    pos1 = grp["last_sample_pos"]
                    if pos1 + 1 < len(sampled_subs):
                        next_f = sampled_subs[pos1 + 1][0]
                        ef = self._refine_transition_frame(
                            cap,
                            ef,
                            next_f,
                            target_text=consensus_txt,
                            find_onset=False,
                            width=width,
                            height=height,
                            crop_y0=refine_y0,
                            crop_y1=refine_y1,
                            roi=roi,
                            band_prior=band_prior,
                        )
                    elif total_frames > 0:
                        ef = total_frames - 1

                ef = max(sf + 1, min(max(1, total_frames - 1), ef))
                ev_dur = (ef - sf) / max(1.0, fps)
                mean_conf = round(float(np.mean(grp["confs"])), 4)
                if ev_dur < self.min_subtitle_duration_sec:
                    continue
                if len(_normalized_chars(consensus_txt)) <= 1 and mean_conf < 0.85:
                    continue

                dur_ratio = (ef - sf) / max(1.0, float(total_frames))
                merged_box = _consensus_bbox(grp["bboxes"], width, height)

                # Compute consensus per-line tight boxes from mode line count
                line_sets: list[list[BBox]] = grp["line_sets"]
                mode_n = Counter(len(ls) for ls in line_sets).most_common(1)[0][0]
                matching_sets = [ls for ls in line_sets if len(ls) == mode_n]
                cons_lines = [
                    _consensus_bbox([ls[li] for ls in matching_sets], width, height)
                    for li in range(mode_n)
                ]

                cat = classify_text_region(
                    merged_box,
                    width,
                    height,
                    duration_ratio=dur_ratio,
                    total_duration_sec=total_dur,
                )
                if cat == "subtitle":
                    sub_counter += 1
                    ev_id = f"sub_{sub_counter:04d}"
                else:
                    ev_id = f"{cat}_{len(events) + 1:04d}"

                events.append(
                    SubtitleMaskEvent(
                        event_id=ev_id,
                        start_sec=round(sf / fps, 3),
                        end_sec=round(ef / fps, 3),
                        start_frame=sf,
                        end_frame=ef,
                        bbox=merged_box,
                        line_bboxes=cons_lines if cat == "subtitle" else [],
                        text=consensus_txt,
                        category=cat,
                        confidence=mean_conf,
                    )
                )
        finally:
            cap.release()
            self._close_backend()

        doc = SubtitleMaskDoc(
            provider=self.name,
            video_path=str(vpath),
            width=width,
            height=height,
            fps=round(fps, 3),
            roi=roi,
            events=events,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "subtitle_masks.json").write_text(
            doc.model_dump_json(indent=2), encoding="utf-8"
        )
        return doc


class RapidOCRSubDetector(_BaseOCRSubDetector):
    """Cross-platform local CPU RapidOCR detector with 2-stage band prior & tight per-line masks."""

    def __init__(
        self,
        *,
        sample_fps: float = 1.0,
        min_confidence: float = 0.50,
        min_subtitle_duration_sec: float = 0.25,
        refine_boundaries: bool = True,
        ocr_fn: Any | None = None,
    ) -> None:
        super().__init__(
            sample_fps=sample_fps,
            min_confidence=min_confidence,
            min_subtitle_duration_sec=min_subtitle_duration_sec,
            refine_boundaries=refine_boundaries,
            ocr_fn=ocr_fn,
        )
        self.name = "rapidocr"
        self._engine: Any | None = None

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "rapidocr-onnxruntime is not installed. Run `uv sync --extra erase`."
            ) from exc
        self._engine = RapidOCR()
        return self._engine

    def _invoke_backend_ocr(self, img_bgr: np.ndarray) -> list[Any]:
        engine = self._ensure_engine()
        raw_res, _ = engine(img_bgr)
        return list(raw_res or [])


class AppleVisionSubDetector(_BaseOCRSubDetector):
    """macOS Apple Vision (ANE / Metal GPU) detector: 3-5x faster than CPU RapidOCR on Mac ARM."""

    def __init__(
        self,
        *,
        sample_fps: float = 1.0,
        min_confidence: float = 0.50,
        min_subtitle_duration_sec: float = 0.25,
        refine_boundaries: bool = True,
        recognition_level: str = "accurate",
        ocr_fn: Any | None = None,
    ) -> None:
        super().__init__(
            sample_fps=sample_fps,
            min_confidence=min_confidence,
            min_subtitle_duration_sec=min_subtitle_duration_sec,
            refine_boundaries=refine_boundaries,
            ocr_fn=ocr_fn,
        )
        self.name = "apple_vision"
        self.recognition_level = recognition_level
        self._client: AppleVisionOCRClient | None = None

    def _downscale_limit_px(self) -> int | None:
        return 1280

    def _ensure_client(self) -> AppleVisionOCRClient:
        if self._client is None:
            self._client = AppleVisionOCRClient(recognition_level=self.recognition_level)
        return self._client

    def _invoke_backend_ocr(self, img_bgr: np.ndarray) -> list[Any]:
        return self._ensure_client().recognize(img_bgr)

    def _close_backend(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def _expand_bbox(bbox: BBox, width: int, height: int, pad: int) -> tuple[int, int, int, int]:
    return (
        max(0, bbox.x1 - pad),
        max(0, bbox.y1 - pad),
        min(width, bbox.x2 + pad),
        min(height, bbox.y2 + pad),
    )


def _feathered_alpha(h: int, w: int, feather: int = 4) -> np.ndarray:
    """Create a 2D `[0, 1]` mask equal to 1 inside and feathered along the outer `feather` px."""
    if feather <= 0 or h <= 2 * feather or w <= 2 * feather:
        return np.ones((h, w, 1), dtype=np.float32)
    ay = np.ones(h, dtype=np.float32)
    ax = np.ones(w, dtype=np.float32)
    ramp = np.linspace(0.2, 1.0, feather, dtype=np.float32)
    ay[:feather] = ramp
    ay[-feather:] = ramp[::-1]
    ax[:feather] = ramp
    ax[-feather:] = ramp[::-1]
    return (ay[:, None] * ax[None, :])[:, :, None]


def inpaint_subtitle_region(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    clean_ref_frame: np.ndarray | None = None,
    prev_frame_bgr: np.ndarray | None = None,
    prev_erased_bgr: np.ndarray | None = None,
    static_mad_thresh: float = 5.0,
    inpaint_radius: int = 3,
    mask_override: np.ndarray | None = None,
) -> np.ndarray:
    """Erase one subtitle box in-place on `frame_bgr`, touching ZERO pixels outside `box`."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return frame_bgr

    bh, bw = y2 - y1, x2 - x1
    alpha = _feathered_alpha(bh, bw, feather=4)

    # 1. Temporal clean background borrow if border ring confirms static shot
    if clean_ref_frame is not None:
        mad = border_ring_mad(frame_bgr, clean_ref_frame, box, ring=10)
        if mad < static_mad_thresh:
            ref_patch = clean_ref_frame[y1:y2, x1:x2].astype(np.float32)
            orig_patch = frame_bgr[y1:y2, x1:x2].astype(np.float32)
            blended = ref_patch * alpha + orig_patch * (1.0 - alpha)
            frame_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
            return frame_bgr

    # 2. Full-resolution ROI OpenCV Telea inpainting (no blurry 0.65x downscale)
    margin = 28
    cx1, cy1 = max(0, x1 - margin), max(0, y1 - margin)
    cx2, cy2 = min(w, x2 + margin), min(h, y2 + margin)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    local_mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
    if mask_override is not None:
        local_mask[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = mask_override[y1:y2, x1:x2]
    else:
        local_mask[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 255
    inpainted_crop = cv2.inpaint(crop, local_mask, inpaint_radius, cv2.INPAINT_TELEA)
    patch = inpainted_crop[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1].astype(np.float32)

    # 3. Gentle temporal stabilization inside mask when inter-frame motion is low
    if prev_frame_bgr is not None and prev_erased_bgr is not None:
        inter_mad = border_ring_mad(frame_bgr, prev_frame_bgr, box, ring=10)
        if inter_mad < 10.0:
            prev_patch = prev_erased_bgr[y1:y2, x1:x2].astype(np.float32)
            patch = 0.72 * patch + 0.28 * prev_patch

    orig_patch = frame_bgr[y1:y2, x1:x2].astype(np.float32)
    blended = patch * alpha + orig_patch * (1.0 - alpha)
    frame_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame_bgr


class OpenCVFastSubEraser(_StreamingROISubEraser):
    """Fast local CPU hard-subtitle eraser: shot-wide clean borrow + tight mask + full-res Telea."""

    def __init__(
        self,
        *,
        extra_pad_px: int = 3,
        frame_margin: int = 2,
        crf: int = 13,
        preset: str = "veryfast",
        inpaint_radius: int = 3,
    ) -> None:
        super().__init__(
            extra_pad_px=extra_pad_px,
            frame_margin=frame_margin,
            crf=crf,
            preset=preset,
        )
        self.name = "fast_opencv"
        self.inpaint_radius = inpaint_radius

    def _inpaint_roi_sequence(
        self,
        roi_frames: list[np.ndarray],
        roi_mask: np.ndarray,
        *,
        clean_before_rois: list[np.ndarray],
        clean_after_rois: list[np.ndarray],
    ) -> list[np.ndarray]:
        del clean_before_rois, clean_after_rois
        unmasked = roi_mask <= 127
        has_unmasked = bool(np.any(unmasked))
        preds: list[np.ndarray] = []
        prev_raw: np.ndarray | None = None
        prev_res: np.ndarray | None = None
        last_key_u: np.ndarray | None = None
        last_key_out: np.ndarray | None = None
        for roi in roi_frames:
            if has_unmasked and last_key_u is not None and last_key_out is not None:
                cur_u = roi[unmasked].astype(np.float32)
                diff = np.abs(cur_u - last_key_u)
                if float(np.mean(diff)) < 1.5 and float(np.percentile(diff, 95)) < 5.0:
                    preds.append(last_key_out)
                    continue
                last_key_u = cur_u
            elif has_unmasked:
                last_key_u = roi[unmasked].astype(np.float32)

            inp = cv2.inpaint(roi, roi_mask, self.inpaint_radius, cv2.INPAINT_TELEA).astype(
                np.float32
            )
            raw_f = roi.astype(np.float32)
            if prev_raw is not None and prev_res is not None:
                if float(np.mean(np.abs(raw_f - prev_raw))) < 10.0:
                    inp = 0.72 * inp + 0.28 * prev_res
            prev_raw = raw_f
            prev_res = inp
            out_u8 = np.clip(inp, 0, 255).astype(np.uint8)
            last_key_out = out_u8
            preds.append(out_u8)
        return preds


def _create_auto_detector(**kw: Any) -> BaseSubDetector:
    if is_apple_vision_available():
        return AppleVisionSubDetector(**kw)
    return RapidOCRSubDetector(**kw)


SUB_DETECTOR_REGISTRY: ProviderRegistry[BaseSubDetector] = ProviderRegistry("sub_detector")
SUB_DETECTOR_REGISTRY.register("auto", _create_auto_detector)
SUB_DETECTOR_REGISTRY.register("apple_vision", lambda **kw: AppleVisionSubDetector(**kw))
SUB_DETECTOR_REGISTRY.register("rapidocr", lambda **kw: RapidOCRSubDetector(**kw))

SUB_ERASER_REGISTRY: ProviderRegistry[BaseSubEraser] = ProviderRegistry("sub_eraser")
SUB_ERASER_REGISTRY.register("fast_opencv", lambda **kw: OpenCVFastSubEraser(**kw))
SUB_ERASER_REGISTRY.register("lama_mps", lambda **kw: LaMaMPSSubEraser(**kw))
SUB_ERASER_REGISTRY.register("propainter_mps", lambda **kw: ProPainterMPSSubEraser(**kw))
