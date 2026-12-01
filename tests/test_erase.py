"""Unit tests for Atom 07 (`detect_subs` & `erase`): OCR filtering, static borrow & inpaint."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from open_vivid_dub.atoms.erase import detect_subs, erase, verify_detect_subs, verify_erase
from open_vivid_dub.providers.erasers import (
    SUB_DETECTOR_REGISTRY,
    SUB_ERASER_REGISTRY,
    OpenCVFastSubEraser,
    RapidOCRSubDetector,
    RawOCRBox,
    classify_text_region,
    group_frame_ocr_boxes,
    inpaint_subtitle_region,
    text_similarity,
)
from open_vivid_dub.schemas import BBox, CheckStatus, SubtitleMaskDoc, SubtitleMaskEvent


def test_erase_registries_and_no_circular_import() -> None:
    assert "rapidocr" in SUB_DETECTOR_REGISTRY.list_names()
    assert "fast_opencv" in SUB_ERASER_REGISTRY.list_names()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from open_vivid_dub.providers.erasers import "
            "SUB_DETECTOR_REGISTRY, SUB_ERASER_REGISTRY",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_classify_and_group_protects_logo_and_title_while_merging_multiline_sub() -> None:
    w, h = 720, 1280
    logo = RawOCRBox(bbox=BBox(x1=524, y1=18, x2=700, y2=62), text="爆款短剧", confidence=0.99)
    title = RawOCRBox(
        bbox=BBox(x1=60, y1=85, x2=660, y2=140), text="第12集｜终极反转", confidence=0.98
    )
    line1 = RawOCRBox(bbox=BBox(x1=120, y1=950, x2=600, y2=995), text="第一行字幕", confidence=0.95)
    line2 = RawOCRBox(
        bbox=BBox(x1=150, y1=1002, x2=570, y2=1048), text="第二行字幕", confidence=0.94
    )

    assert classify_text_region(logo.bbox, w, h) == "logo"
    assert classify_text_region(title.bbox, w, h) == "title"
    assert classify_text_region(line1.bbox, w, h) == "subtitle"

    merged_sub, others = group_frame_ocr_boxes([logo, title, line1, line2], w, h)
    assert merged_sub is not None
    assert merged_sub.text == "第一行字幕第二行字幕"
    assert merged_sub.bbox.y1 <= 950 and merged_sub.bbox.y2 >= 1048
    assert len(others) == 2
    assert {o.text for o in others} == {"爆款短剧", "第12集｜终极反转"}
    assert text_similarity("第一行字幕", "第一行字幕。") == 1.0


def test_inpaint_subtitle_region_preserves_non_mask_pixels_exactly() -> None:
    h, w = 240, 320
    clean_bg = np.full((h, w, 3), 80, dtype=np.uint8)
    clean_bg[:, :, 1] = 120
    frame = clean_bg.copy()
    # Draw bright fake subtitle inside [60, 170, 260, 210] and a corner logo at [240, 10, 310, 35]
    cv2.putText(frame, "SUBTITLE", (80, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, "LOGO", (245, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    orig_logo = frame[10:35, 240:310].copy()

    box = (60, 170, 260, 210)
    # 1. Static clean borrow should restore almost exact clean_bg
    out_static = inpaint_subtitle_region(frame.copy(), box, clean_ref_frame=clean_bg)
    assert np.array_equal(out_static[10:35, 240:310], orig_logo)
    mse_static = float(
        np.mean((out_static[170:210, 60:260].astype(float) - clean_bg[170:210, 60:260]) ** 2)
    )
    assert mse_static < 5.0

    # 2. Dynamic Telea fallback (no clean_ref) must still leave logo/non-mask untouched
    out_telea = inpaint_subtitle_region(frame.copy(), box, clean_ref_frame=None)
    assert np.array_equal(out_telea[10:35, 240:310], orig_logo)
    mse_telea = float(
        np.mean((out_telea[170:210, 60:260].astype(float) - clean_bg[170:210, 60:260]) ** 2)
    )
    assert mse_telea < 25.0


def _write_h264_video(path: Path, frames: list[np.ndarray], fps: int = 24) -> None:
    from open_vivid_dub.media_tools import resolve_ffmpeg

    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            resolve_ffmpeg(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def test_detect_and_erase_end_to_end_on_synthetic_video(tmp_path: Path) -> None:
    w, h, fps, n_frames = 320, 240, 24, 48
    clean_path = tmp_path / "clean.mp4"
    hardsub_path = tmp_path / "hardsub.mp4"

    clean_frames: list[np.ndarray] = []
    sub_frames: list[np.ndarray] = []
    for i in range(n_frames):
        base = np.full((h, w, 3), 65, dtype=np.uint8)
        base[:, :, 0] = 90
        # Keep top-right logo in BOTH clean and hardsub (logo must NOT be erased!)
        cv2.rectangle(base, (250, 10), (310, 34), (20, 200, 200), -1)
        clean_frames.append(base)
        sub_frame = base.copy()
        if 12 <= i <= 35:
            cv2.rectangle(sub_frame, (60, 175), (260, 215), (255, 255, 255), -1)
        sub_frames.append(sub_frame)
    _write_h264_video(clean_path, clean_frames, fps=fps)
    _write_h264_video(hardsub_path, sub_frames, fps=fps)

    # Mock OCR that detects bright rectangle in bottom region + constant top-right logo
    def _mock_ocr(img: np.ndarray) -> list[tuple[list[list[float]], str, float]]:
        ih, iw = img.shape[:2]
        res: list[tuple[list[list[float]], str, float]] = []
        if ih == h:
            res.append(([[250, 10], [310, 10], [310, 34], [250, 34]], "LOGO", 0.99))
            sub_region = img[175:215, 60:260]
            y_off = 175
        else:
            sub_region = img[175 - int(round(h * 0.48)) : 215 - int(round(h * 0.48)), 60:260]
            y_off = 175 - int(round(h * 0.48))
        if float(np.mean(sub_region)) > 200.0:
            res.append(
                (
                    [[60, y_off], [260, y_off], [260, y_off + 40], [60, y_off + 40]],
                    "测试字幕",
                    0.98,
                )
            )
        return res

    gt_doc = SubtitleMaskDoc(
        provider="gt",
        video_path=str(hardsub_path),
        width=w,
        height=h,
        fps=float(fps),
        events=[
            SubtitleMaskEvent(
                event_id="logo_0001",
                start_sec=0.0,
                end_sec=2.0,
                start_frame=0,
                end_frame=47,
                bbox=BBox(x1=250, y1=10, x2=310, y2=34),
                text="LOGO",
                category="logo",
            ),
            SubtitleMaskEvent(
                event_id="sub_0001",
                start_sec=0.5,
                end_sec=1.458,
                start_frame=12,
                end_frame=35,
                bbox=BBox(x1=60, y1=175, x2=260, y2=215),
                text="测试字幕",
                category="subtitle",
            ),
        ],
        elapsed_sec=0.0,
    )
    gt_path = tmp_path / "gt_masks.json"
    gt_path.write_text(gt_doc.model_dump_json(indent=2), encoding="utf-8")

    det = RapidOCRSubDetector(sample_fps=4.0, refine_boundaries=True, ocr_fn=_mock_ocr)
    out_dir = tmp_path / "07_erase"
    pred_doc = detect_subs(hardsub_path, out_dir, detector_instance=det)

    ev_det = verify_detect_subs(pred_doc, gt_mask_path=gt_path)
    assert ev_det.status == CheckStatus.PASS

    eraser = OpenCVFastSubEraser(extra_pad_px=4, crf=14)
    er_res = erase(hardsub_path, pred_doc, out_dir, eraser_instance=eraser)
    assert Path(er_res.clean_video_path).exists()

    ev_er = verify_erase(
        er_res,
        gt_clean_video_path=clean_path,
        gt_mask_path=gt_path,
        min_vmaf=75.0,
    )
    assert ev_er.status == CheckStatus.PASS
