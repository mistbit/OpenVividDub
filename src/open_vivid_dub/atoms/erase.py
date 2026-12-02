"""Atom 07 (`detect_subs` & `erase`): Hard-subtitle detection, filtering & video inpainting."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from open_vivid_dub.config import get_settings
from open_vivid_dub.evals.erase_eval import evaluate_detect_subs, evaluate_erase
from open_vivid_dub.providers.base import BaseSubDetector, BaseSubEraser
from open_vivid_dub.providers.erasers import SUB_DETECTOR_REGISTRY, SUB_ERASER_REGISTRY
from open_vivid_dub.schemas import AtomEvalResult, BBox, EraseResult, SubtitleMaskDoc


def detect_subs(
    video_path: Path,
    output_dir: Path,
    *,
    provider: str | None = None,
    roi: BBox | None = None,
    sample_fps: float = 1.0,
    refine_boundaries: bool = True,
    detector_instance: BaseSubDetector | None = None,
) -> SubtitleMaskDoc:
    """Atom 07A: Detect hard subtitles and separate them from logos, titles, and scene text."""
    if detector_instance is None:
        prov_name = provider or get_settings().detect_subs_provider
        detector_instance = SUB_DETECTOR_REGISTRY.create(
            prov_name,
            sample_fps=sample_fps,
            refine_boundaries=refine_boundaries,
        )
    return detector_instance.detect(video_path, output_dir, roi=roi)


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
    eraser_instance: BaseSubEraser | None = None,
) -> EraseResult:
    """Atom 07B: Erase detected `subtitle` regions while leaving logos, titles & background safe."""
    doc = (
        SubtitleMaskDoc.model_validate_json(mask_doc.read_text(encoding="utf-8"))
        if isinstance(mask_doc, Path)
        else mask_doc
    )
    if eraser_instance is None:
        prov_name = provider or (
            "propainter_mps" if mode == "clean" else get_settings().erase_provider
        )
        eraser_instance = SUB_ERASER_REGISTRY.create(prov_name)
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
