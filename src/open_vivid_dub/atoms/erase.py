"""Atom 07 (`detect_subs` & `erase`): Hard-subtitle & Bilibili watermark erasure."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import cv2

from open_vivid_dub.config import get_settings
from open_vivid_dub.evals.erase_eval import evaluate_detect_subs, evaluate_erase
from open_vivid_dub.providers.base import BaseSubDetector, BaseSubEraser
from open_vivid_dub.providers.erase_neural import _StreamingROISubEraser
from open_vivid_dub.providers.erasers import SUB_DETECTOR_REGISTRY, SUB_ERASER_REGISTRY
from open_vivid_dub.providers.watermark import detect_watermarks_for_video
from open_vivid_dub.schemas import AtomEvalResult, BBox, EraseResult, SubtitleMaskDoc


def _probe_video_header(video_path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    finally:
        cap.release()
    return w, h, round(fps, 3)


def detect_subs(
    video_path: Path,
    output_dir: Path,
    *,
    provider: str | None = None,
    roi: BBox | None = None,
    sample_fps: float = 1.0,
    refine_boundaries: bool = True,
    detect_subtitles: bool = True,
    detect_watermark: bool = False,
    watermark_box: BBox | str | None = None,
    detector_instance: BaseSubDetector | None = None,
) -> SubtitleMaskDoc:
    """Atom 07A: Detect hard subtitles and/or Bilibili official corner watermarks."""
    t0 = time.perf_counter()
    vpath = video_path.resolve()
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if detect_subtitles:
        if detector_instance is None:
            prov_name = provider or get_settings().detect_subs_provider
            detector_instance = SUB_DETECTOR_REGISTRY.create(
                prov_name,
                sample_fps=sample_fps,
                refine_boundaries=refine_boundaries,
            )
        doc = detector_instance.detect(vpath, out_dir, roi=roi)
    else:
        w, h, fps = _probe_video_header(vpath)
        doc = SubtitleMaskDoc(
            provider="bilibili_watermark" if detect_watermark else "none",
            video_path=str(vpath),
            width=w,
            height=h,
            fps=fps,
            roi=roi,
            events=[],
            elapsed_sec=0.0,
        )

    if detect_watermark:
        wm_events = detect_watermarks_for_video(
            vpath,
            out_dir,
            watermark_box=watermark_box,
        )
        non_wm = [e for e in doc.events if e.category != "watermark"]
        doc = doc.model_copy(
            update={
                "watermark_checked": True,
                "events": non_wm + wm_events,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
        )
        (out_dir / "subtitle_masks.json").write_text(
            doc.model_dump_json(indent=2), encoding="utf-8"
        )
    elif not detect_subtitles:
        doc = doc.model_copy(update={"elapsed_sec": round(time.perf_counter() - t0, 3)})
        (out_dir / "subtitle_masks.json").write_text(
            doc.model_dump_json(indent=2), encoding="utf-8"
        )

    return doc


def verify_detect_subs(
    doc: SubtitleMaskDoc | Path,
    *,
    case_id: str = "ad_hoc",
    gt_mask_path: Path | None = None,
    iou_threshold: float = 0.5,
    max_false_positive_rate: float = 0.05,
) -> AtomEvalResult:
    """Verify Atom 07A detection F1/IoU, OCR CER, and non-subtitle (logo/title) FP rate."""
    mask_doc = (
        SubtitleMaskDoc.model_validate_json(doc.read_text(encoding="utf-8"))
        if isinstance(doc, Path)
        else doc
    )
    return evaluate_detect_subs(
        mask_doc,
        case_id=case_id,
        gt_mask_path=gt_mask_path,
        iou_threshold=iou_threshold,
        max_false_positive_rate=max_false_positive_rate,
    )


def erase(
    video_path: Path,
    mask_doc: SubtitleMaskDoc | Path,
    output_dir: Path,
    *,
    provider: str | None = None,
    mode: Literal["fast", "clean"] = "fast",
    watermark_provider: str | None = None,
    eraser_instance: BaseSubEraser | None = None,
    watermark_eraser_instance: BaseSubEraser | None = None,
) -> EraseResult:
    """Atom 07B: Erase detected `subtitle` and/or `watermark` regions in a single pass."""
    doc = (
        SubtitleMaskDoc.model_validate_json(mask_doc.read_text(encoding="utf-8"))
        if isinstance(mask_doc, Path)
        else mask_doc
    )
    settings = get_settings()
    has_subs = any(e.category == "subtitle" for e in doc.events)
    has_wms = any(e.category == "watermark" for e in doc.events)

    sub_prov_name = provider or (
        "propainter_mps" if mode == "clean" else settings.erase_provider
    )
    wm_prov_name = watermark_provider or settings.watermark_erase_provider or sub_prov_name

    if eraser_instance is None:
        # When erasing ONLY watermarks, instantiate the configured watermark provider directly
        # so we never load an unused subtitle inpainting model.
        primary_prov = wm_prov_name if (has_wms and not has_subs) else sub_prov_name
        eraser_instance = SUB_ERASER_REGISTRY.create(primary_prov)

    wm_eraser = watermark_eraser_instance
    if (
        wm_eraser is None
        and has_wms
        and has_subs
        and wm_prov_name != getattr(eraser_instance, "name", sub_prov_name)
    ):
        wm_eraser = SUB_ERASER_REGISTRY.create(wm_prov_name)

    if isinstance(eraser_instance, _StreamingROISubEraser) and (
        wm_eraser is None or isinstance(wm_eraser, _StreamingROISubEraser)
    ):
        return eraser_instance.erase(
            video_path,
            doc,
            output_dir,
            mode=mode,
            watermark_eraser=wm_eraser,
        )
    return eraser_instance.erase(video_path, doc, output_dir, mode=mode)


def verify_erase(
    result: EraseResult | Path,
    *,
    case_id: str = "ad_hoc",
    gt_clean_video_path: Path | None = None,
    gt_mask_path: Path | None = None,
    min_mask_psnr_db: float = 28.0,
    min_non_mask_psnr_db: float = 42.0,
    min_vmaf: float = 88.0,
    max_flicker_ratio: float = 1.35,
) -> AtomEvalResult:
    """Verify Atom 07B erasure quality: VMAF, mask PSNR, non-mask PSNR, and temporal flicker."""
    res = (
        EraseResult.model_validate_json(result.read_text(encoding="utf-8"))
        if isinstance(result, Path)
        else result
    )
    return evaluate_erase(
        res,
        case_id=case_id,
        gt_clean_video_path=gt_clean_video_path,
        gt_mask_path=gt_mask_path,
        min_mask_psnr_db=min_mask_psnr_db,
        min_non_mask_psnr_db=min_non_mask_psnr_db,
        min_vmaf=min_vmaf,
        max_flicker_ratio=max_flicker_ratio,
    )
