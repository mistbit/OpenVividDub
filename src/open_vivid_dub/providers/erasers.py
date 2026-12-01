"""Pluggable hard-subtitle detectors and video erasers for Atom 07 (`detect_subs` & `erase`)."""

from __future__ import annotations

import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.providers.base import BaseSubDetector, BaseSubEraser, ProviderRegistry
from open_vivid_dub.schemas import BBox, EraseResult, SubtitleMaskDoc, SubtitleMaskEvent


@dataclass(slots=True)
class RawOCRBox:
    """Single OCR detection box on one video frame."""

    bbox: BBox
    text: str
    confidence: float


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
        # Persistent static text frozen across almost the entire video is a banner/logo, not a sub
        if total_duration_sec >= 20.0 and duration_ratio >= 0.75:
            return "scene"
        return "subtitle"

    return "scene"


def group_frame_ocr_boxes(
    boxes: list[RawOCRBox],
    width: int,
    height: int,
    *,
    min_confidence: float = 0.50,
    pad_x: int | None = None,
    pad_y: int | None = None,
) -> tuple[RawOCRBox | None, list[RawOCRBox]]:
    """Group multi-line subtitle detections in the lower band and separate distractors."""
    sub_lines: list[RawOCRBox] = []
    other_boxes: list[RawOCRBox] = []

    for item in boxes:
        if item.confidence < min_confidence or not item.text.strip():
            continue
        cat = classify_text_region(item.bbox, width, height)
        if cat == "subtitle":
            sub_lines.append(item)
        else:
            other_boxes.append(item)

    if not sub_lines:
        return None, other_boxes

    # Sort top-to-bottom then left-to-right and cluster stacked subtitle lines
    sub_lines.sort(key=lambda r: (r.bbox.y1, r.bbox.x1))
    avg_h = float(np.mean([r.bbox.height for r in sub_lines]))
    max_vgap = max(28.0, avg_h * 1.65)

    clusters: list[list[RawOCRBox]] = [[sub_lines[0]]]
    for item in sub_lines[1:]:
        prev_y2 = max(r.bbox.y2 for r in clusters[-1])
        if item.bbox.y1 - prev_y2 <= max_vgap:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    # Pick the primary bottom-most multi-char subtitle cluster; demote stray clusters to other_boxes
    primary = max(
        clusters,
        key=lambda cl: (
            sum(len(r.text.strip()) for r in cl),
            max(r.bbox.y2 for r in cl),
        ),
    )
    for cl in clusters:
        if cl is not primary:
            other_boxes.extend(cl)

    px = pad_x if pad_x is not None else max(4, int(round(0.012 * width)))
    py = pad_y if pad_y is not None else max(3, int(round(0.008 * height)))
    merged_bbox = _union_bboxes([r.bbox for r in primary], width, height, pad_x=px, pad_y=py)
    merged_text = "".join(r.text.strip() for r in primary)
    mean_conf = round(float(np.mean([r.confidence for r in primary])), 4)
    return RawOCRBox(bbox=merged_bbox, text=merged_text, confidence=mean_conf), other_boxes


class RapidOCRSubDetector(BaseSubDetector):
    """Local CPU RapidOCR hard-subtitle detector with distractor filter & boundary refinement."""

    def __init__(
        self,
        *,
        sample_fps: float = 1.25,
        min_confidence: float = 0.50,
        min_subtitle_duration_sec: float = 0.25,
        refine_boundaries: bool = True,
        ocr_fn: Any | None = None,
    ) -> None:
        self.name = "rapidocr"
        self.sample_fps = max(0.5, sample_fps)
        self.min_confidence = min_confidence
        self.min_subtitle_duration_sec = min_subtitle_duration_sec
        self.refine_boundaries = refine_boundaries
        self._ocr_fn = ocr_fn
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
        if self._ocr_fn is None and iw > 800:
            scale = 800.0 / float(iw)
            ocr_img = cv2.resize(
                img_bgr,
                (800, max(16, int(round(ih * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        if self._ocr_fn is not None:
            raw_res = self._ocr_fn(ocr_img)
        else:
            engine = self._ensure_engine()
            raw_res, _ = engine(ocr_img)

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
        roi: BBox | None,
    ) -> RawOCRBox | None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        if roi is not None:
            crop = frame[roi.y1 : roi.y2, roi.x1 : roi.x2]
            ox, oy = roi.x1, roi.y1
        else:
            crop = frame[crop_y0:height, 0:width]
            ox, oy = 0, crop_y0
        boxes = self._run_ocr_on_image(
            crop, offset_x=ox, offset_y=oy, frame_w=width, frame_h=height
        )
        sub_box, _ = group_frame_ocr_boxes(boxes, width, height, min_confidence=self.min_confidence)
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
        roi: BBox | None,
        max_steps: int = 4,
    ) -> int:
        """Binary-search exact onset/offset frame within `[lo, hi]` using subtitle-band crop OCR."""
        left, right = lo, hi
        steps = 0
        while right - left > 1 and steps < max_steps:
            mid = (left + right) // 2
            det = self._detect_subtitle_at_frame(
                cap, mid, width=width, height=height, crop_y0=crop_y0, roi=roi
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
        return right if find_onset else left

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
            full_frame_stride = max(1, int(round(self.sample_fps * 2.5)))

            # Collect sampled frame indices and read SEQUENTIALLY via grab() to avoid
            # expensive O(GOP) H.264 backward keyframe seeks (~10x faster on HD video).
            sample_indices = list(range(0, max(1, total_frames), step))
            if total_frames > 1 and sample_indices[-1] != total_frames - 1:
                sample_indices.append(total_frames - 1)
            sample_set = set(sample_indices)

            sampled_subs: list[tuple[int, RawOCRBox | None]] = []
            distractor_tracks: list[dict[str, Any]] = []
            prev_sub_gray: np.ndarray | None = None
            prev_sub_det: RawOCRBox | None = None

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
                    sampled_subs.append((fidx, None))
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

                # Fast pixel-diff skip on intermediate subtitle-only frames
                sub_gray = cv2.cvtColor(sub_crop, cv2.COLOR_BGR2GRAY)
                if (
                    not run_full
                    and prev_sub_gray is not None
                    and sub_gray.shape == prev_sub_gray.shape
                ):
                    diff = cv2.absdiff(sub_gray, prev_sub_gray)
                    if float(np.mean(diff)) < 1.8 and float(np.percentile(diff, 95)) < 6.0:
                        sampled_subs.append((fidx, prev_sub_det))
                        continue

                if run_full:
                    boxes = self._run_ocr_on_image(frame, frame_w=width, frame_h=height)
                else:
                    boxes = self._run_ocr_on_image(
                        sub_crop, offset_x=ox, offset_y=oy, frame_w=width, frame_h=height
                    )

                sub_det, others = group_frame_ocr_boxes(
                    boxes, width, height, min_confidence=self.min_confidence
                )
                sampled_subs.append((fidx, sub_det))
                prev_sub_gray = sub_gray
                prev_sub_det = sub_det

                # Track persistent non-subtitle distractors (logos, titles, scene text)
                for ob in others:
                    matched_track = None
                    for tr in distractor_tracks:
                        if _bbox_iou(tr["bbox"], ob.bbox) >= 0.35 or (
                            text_similarity(tr["text"], ob.text) >= 0.70
                            and abs(tr["bbox"].y1 - ob.bbox.y1) < 0.08 * height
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
                        "texts": [det.text],
                        "confs": [det.confidence],
                    }
                )

            events: list[SubtitleMaskEvent] = []

            # Add distractor events first (logos / titles / scene)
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

            # Refine subtitle boundaries & emit subtitle events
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
                            crop_y0=crop_y0,
                            roi=roi,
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
                            crop_y0=crop_y0,
                            roi=roi,
                        )
                    elif total_frames > 0:
                        ef = total_frames - 1

                ef = max(sf + 1, min(max(1, total_frames - 1), ef))
                ev_dur = (ef - sf) / max(1.0, fps)
                mean_conf = round(float(np.mean(grp["confs"])), 4)
                # Filter transient 1–4 frame OCR noise hallucinations (e.g. stray single character)
                if ev_dur < self.min_subtitle_duration_sec:
                    continue
                if len(_normalized_chars(consensus_txt)) <= 1 and mean_conf < 0.85:
                    continue

                dur_ratio = (ef - sf) / max(1.0, float(total_frames))
                # Use outlier-robust percentile bbox across frames in this event
                merged_box = _consensus_bbox(grp["bboxes"], width, height)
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
                        text=consensus_txt,
                        category=cat,
                        confidence=mean_conf,
                    )
                )
        finally:
            cap.release()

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


def _expand_bbox(bbox: BBox, width: int, height: int, pad: int) -> tuple[int, int, int, int]:
    return (
        max(0, bbox.x1 - pad),
        max(0, bbox.y1 - pad),
        min(width, bbox.x2 + pad),
        min(height, bbox.y2 + pad),
    )


def _border_ring_mad(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    box: tuple[int, int, int, int],
    ring: int = 10,
) -> float:
    """Compute mean absolute difference on a `ring`-pixel border immediately outside `box`."""
    h, w = frame_a.shape[:2]
    x1, y1, x2, y2 = box
    rx1, ry1 = max(0, x1 - ring), max(0, y1 - ring)
    rx2, ry2 = min(w, x2 + ring), min(h, y2 + ring)
    mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
    mask[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1] = False
    if not np.any(mask):
        return 255.0
    patch_a = frame_a[ry1:ry2, rx1:rx2][mask].astype(np.float32)
    patch_b = frame_b[ry1:ry2, rx1:rx2][mask].astype(np.float32)
    return float(np.mean(np.abs(patch_a - patch_b)))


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
        mad = _border_ring_mad(frame_bgr, clean_ref_frame, box, ring=10)
        if mad < static_mad_thresh:
            ref_patch = clean_ref_frame[y1:y2, x1:x2].astype(np.float32)
            orig_patch = frame_bgr[y1:y2, x1:x2].astype(np.float32)
            blended = ref_patch * alpha + orig_patch * (1.0 - alpha)
            frame_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
            return frame_bgr

    # 2. Fast ROI-cropped OpenCV Telea inpainting (downscale large ROIs for 2.5x speed + smoothness)
    margin = 28
    cx1, cy1 = max(0, x1 - margin), max(0, y1 - margin)
    cx2, cy2 = min(w, x2 + margin), min(h, y2 + margin)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    local_mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
    local_mask[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 255
    if bh * bw > 45000:
        sh = max(16, int(round(crop.shape[0] * 0.65)))
        sw = max(16, int(round(crop.shape[1] * 0.65)))
        small_crop = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(local_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        small_inp = cv2.inpaint(
            small_crop, small_mask, max(3, inpaint_radius - 1), cv2.INPAINT_TELEA
        )
        inpainted_crop = cv2.resize(
            small_inp, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    else:
        inpainted_crop = cv2.inpaint(crop, local_mask, inpaint_radius, cv2.INPAINT_TELEA)
    patch = inpainted_crop[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1].astype(np.float32)

    # 3. Gentle temporal stabilization inside mask when inter-frame motion is low
    if prev_frame_bgr is not None and prev_erased_bgr is not None:
        inter_mad = _border_ring_mad(frame_bgr, prev_frame_bgr, box, ring=10)
        if inter_mad < 10.0:
            prev_patch = prev_erased_bgr[y1:y2, x1:x2].astype(np.float32)
            patch = 0.72 * patch + 0.28 * prev_patch

    orig_patch = frame_bgr[y1:y2, x1:x2].astype(np.float32)
    blended = patch * alpha + orig_patch * (1.0 - alpha)
    frame_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame_bgr


class OpenCVFastSubEraser(BaseSubEraser):
    """Fast local CPU hard-subtitle eraser: temporal clean borrow + ROI OpenCV Telea + CRF14."""

    def __init__(
        self,
        *,
        extra_pad_px: int = 3,
        frame_margin: int = 1,
        crf: int = 13,
        preset: str = "veryfast",
    ) -> None:
        self.name = "fast_opencv"
        self.extra_pad_px = extra_pad_px
        self.frame_margin = frame_margin
        self.crf = crf
        self.preset = preset

    def erase(
        self,
        video_path: Path,
        mask_doc: SubtitleMaskDoc,
        output_dir: Path,
        *,
        mode: Literal["fast", "clean"] = "fast",
    ) -> EraseResult:
        t0 = time.perf_counter()
        vpath = video_path.resolve()
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        mask_path = out_dir / "subtitle_masks.json"
        mask_path.write_text(mask_doc.model_dump_json(indent=2), encoding="utf-8")
        out_video = out_dir / "clean_video.mp4"

        sub_events = [e for e in mask_doc.events if e.category == "subtitle"]
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for erasure: {vpath}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or mask_doc.fps or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Pre-fetch candidate clean reference frames right before/after each subtitle event
        clean_refs: dict[str, list[np.ndarray]] = {}
        active_by_frame: dict[int, list[SubtitleMaskEvent]] = {}
        for ev in sub_events:
            sf = max(0, ev.start_frame - self.frame_margin)
            ef = min(max(0, total_frames - 1), ev.end_frame + self.frame_margin)
            for f in range(sf, ef + 1):
                active_by_frame.setdefault(f, []).append(ev)

        # Grab clean frames at gap boundaries (frames with NO active subtitle!)
        for ev in sub_events:
            refs: list[np.ndarray] = []
            for cand_f in (
                ev.start_frame - self.frame_margin - 2,
                ev.end_frame + self.frame_margin + 2,
            ):
                if 0 <= cand_f < total_frames and cand_f not in active_by_frame:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cand_f)
                    ok, ref_img = cap.read()
                    if ok and ref_img is not None:
                        refs.append(ref_img)
            if refs:
                clean_refs[ev.event_id] = refs

        # Stream sequential BGR24 frames via FFmpeg decode -> inpaint -> FFmpeg encode
        # so input & output share the exact same color matrix (preserving non-mask PSNR > 48 dB).
        cap.release()
        ffmpeg = resolve_ffmpeg()
        dec_cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(vpath),
            "-sws_flags",
            "accurate_rnd+full_chroma_int",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        enc_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
            "-i",
            str(vpath),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-sws_flags",
            "accurate_rnd+full_chroma_int",
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out_video),
        ]
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert dec_proc.stdout is not None and enc_proc.stdin is not None

        frame_bytes = width * height * 3
        prev_raw: np.ndarray | None = None
        prev_erased: np.ndarray | None = None
        fidx = 0
        try:
            while True:
                raw_buf = dec_proc.stdout.read(frame_bytes)
                if len(raw_buf) < frame_bytes:
                    break
                evs = active_by_frame.get(fidx)
                if evs:
                    frame = np.frombuffer(raw_buf, dtype=np.uint8).reshape(height, width, 3).copy()
                    raw_copy = frame.copy()
                    for ev in evs:
                        box = _expand_bbox(ev.bbox, width, height, self.extra_pad_px)
                        best_ref: np.ndarray | None = None
                        best_mad = 999.0
                        for ref_img in clean_refs.get(ev.event_id, []):
                            m = _border_ring_mad(raw_copy, ref_img, box, ring=10)
                            if m < best_mad:
                                best_mad = m
                                best_ref = ref_img
                        inpaint_subtitle_region(
                            frame,
                            box,
                            clean_ref_frame=best_ref,
                            prev_frame_bgr=prev_raw,
                            prev_erased_bgr=prev_erased,
                        )
                    prev_raw = raw_copy
                    prev_erased = frame.copy()
                    enc_proc.stdin.write(frame.tobytes())
                else:
                    prev_raw = None
                    prev_erased = None
                    enc_proc.stdin.write(raw_buf)
                fidx += 1
        finally:
            dec_proc.stdout.close()
            dec_proc.wait()
            enc_proc.stdin.close()
            stderr_bytes = enc_proc.stderr.read() if enc_proc.stderr else b""
            ret = enc_proc.wait()
            if ret != 0:
                raise RuntimeError(
                    f"FFmpeg encode failed during Atom 07 erase: {stderr_bytes.decode()[:400]}"
                )

        res = EraseResult(
            provider=self.name,
            mode=mode,
            input_video_path=str(vpath),
            mask_doc_path=str(mask_path),
            clean_video_path=str(out_video),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            estimated_cost_cny=0.0,
        )
        (out_dir / "erase_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res


SUB_DETECTOR_REGISTRY: ProviderRegistry[BaseSubDetector] = ProviderRegistry("sub_detector")
SUB_DETECTOR_REGISTRY.register("rapidocr", lambda **kw: RapidOCRSubDetector(**kw))

SUB_ERASER_REGISTRY: ProviderRegistry[BaseSubEraser] = ProviderRegistry("sub_eraser")
SUB_ERASER_REGISTRY.register("fast_opencv", lambda **kw: OpenCVFastSubEraser(**kw))
