"""Unit tests for Atom 07 (`detect_subs` & `erase`): OCR filtering, static borrow & inpaint."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from open_vivid_dub.atoms.erase import detect_subs, erase, verify_detect_subs, verify_erase
from open_vivid_dub.providers.erase_neural import (
    mps_deform_conv2d,
    refine_stroke_mask_if_transparent,
)
from open_vivid_dub.providers.erasers import (
    SUB_DETECTOR_REGISTRY,
    SUB_ERASER_REGISTRY,
    OpenCVFastSubEraser,
    RapidOCRSubDetector,
    RawOCRBox,
    classify_text_region,
    group_frame_ocr_boxes,
    infer_subtitle_band_prior,
    inpaint_subtitle_region,
    text_similarity,
)
from open_vivid_dub.schemas import BBox, CheckStatus, SubtitleMaskDoc, SubtitleMaskEvent


def test_erase_registries_and_no_circular_import() -> None:
    det_names = SUB_DETECTOR_REGISTRY.list_names()
    er_names = SUB_ERASER_REGISTRY.list_names()
    assert {"auto", "apple_vision", "rapidocr"}.issubset(det_names)
    assert {"fast_opencv", "lama_mps", "propainter_mps"}.issubset(er_names)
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


def test_band_prior_beats_midscreen_ppt_cover_and_speaker_title() -> None:
    w, h = 1280, 720
    # Simulate 6 normal bottom-subtitle frames to lock the global band prior (~y=645..683, h=38)
    raw_samples: list[tuple[int, list[RawOCRBox]]] = [
        (
            i * 30,
            [
                RawOCRBox(
                    bbox=BBox(x1=310, y1=645, x2=960, y2=683),
                    text=f"正常底部硬字幕第{i}句",
                    confidence=0.98,
                )
            ],
        )
        for i in range(6)
    ]
    prior = infer_subtitle_band_prior(raw_samples, w, h)
    assert prior is not None
    by_min, by_max, med_h = prior
    assert 520.0 <= by_min <= 620.0
    assert by_max >= 683.0
    assert 30.0 <= med_h <= 46.0

    # Case A: Dense 60-char mid-screen PPT table + short bottom subtitle -> bottom sub MUST win
    ppt_row1 = RawOCRBox(
        bbox=BBox(x1=165, y1=395, x2=1060, y2=435),
        text="驾驶员始终在环，持续监督系统无法继续或即将超出ODD接管请求时发出请求",
        confidence=0.97,
    )
    ppt_row2 = RawOCRBox(
        bbox=BBox(x1=165, y1=450, x2=1060, y2=490),
        text="责任划分：驾驶员承担驾驶监督责任，责任在系统与驾驶员之间划分清楚",
        confidence=0.97,
    )
    real_sub = RawOCRBox(
        bbox=BBox(x1=380, y1=647, x2=900, y2=682),
        text="而L3级自动驾驶发生本质变化。",
        confidence=0.99,
    )
    sub_det, others = group_frame_ocr_boxes([ppt_row1, ppt_row2, real_sub], w, h, band_prior=prior)
    assert sub_det is not None
    assert "L3级" in sub_det.text
    assert sub_det.bbox.y1 >= 635 and sub_det.bbox.height < 60
    assert len(others) == 2

    # Case B: Opening cover giant headline (>13.5% height) MUST NOT be labeled subtitle
    giant_cover = RawOCRBox(
        bbox=BBox(x1=40, y1=420, x2=1140, y2=560),
        text="发布会上的话为什么总要事后补救？",
        confidence=0.99,
    )
    sub_cover, cover_others = group_frame_ocr_boxes([giant_cover], w, h, band_prior=prior)
    assert sub_cover is None
    assert len(cover_others) == 1

    # Case C: Speaker title stays separate; 2 unequal lines -> 2 tight boxes
    speaker_title = RawOCRBox(
        bbox=BBox(x1=660, y1=470, x2=960, y2=510),
        text="华为常务董事终端BG董事长",
        confidence=0.96,
    )
    line1 = RawOCRBox(
        bbox=BBox(x1=280, y1=608, x2=1000, y2=642),
        text="同时提醒用户使用辅助驾驶必须专心开车",
        confidence=0.98,
    )
    line2 = RawOCRBox(
        bbox=BBox(x1=520, y1=648, x2=760, y2=682),
        text="开车不能睡觉。",
        confidence=0.98,
    )
    sub_two, title_others = group_frame_ocr_boxes(
        [speaker_title, line1, line2], w, h, band_prior=prior
    )
    assert sub_two is not None
    assert len(sub_two.line_bboxes) == 2
    assert sub_two.line_bboxes[1].width < sub_two.line_bboxes[0].width * 0.55
    assert any("华为" in o.text for o in title_others)


def test_refine_stroke_mask_distinguishes_transparent_vs_opaque_box() -> None:
    h, w = 144, 400
    box_mask = np.zeros((h, w), dtype=np.uint8)
    box_mask[44:100, 40:360] = 255

    # 1. Transparent bright subtitle over mid-gray moving background -> stroke mask shrinks area
    trans_frames: list[np.ndarray] = []
    for i in range(8):
        bg = np.full((h, w, 3), 115 + (i % 3) * 10, dtype=np.uint8)
        cv2.putText(bg, "HELLO SUB", (70, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        trans_frames.append(bg)
    stk_mask = refine_stroke_mask_if_transparent(trans_frames, box_mask)
    assert 0.20 * box_mask.sum() <= stk_mask.sum() < 0.85 * box_mask.sum()

    # 2. Opaque black subtitle box (like drama hardsubs) -> MUST preserve full box mask!
    boxed_frames: list[np.ndarray] = []
    for _ in range(8):
        bg = np.full((h, w, 3), 150, dtype=np.uint8)
        bg[44:100, 40:360] = (10, 10, 10)
        cv2.putText(bg, "DRAMA SUB", (70, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 255), 3)
        boxed_frames.append(bg)
    kept_mask = refine_stroke_mask_if_transparent(boxed_frames, box_mask)
    assert np.array_equal(kept_mask, box_mask)


def test_mps_deform_conv2d_matches_standard_conv_when_offsets_zero() -> None:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(42)
    x = torch.randn(1, 16, 12, 16, dtype=torch.float32)
    w = torch.randn(8, 16, 3, 3, dtype=torch.float32)
    b = torch.randn(8, dtype=torch.float32)
    offset = torch.zeros(1, 2 * 4 * 9, 12, 16, dtype=torch.float32)
    mask = torch.ones(1, 4 * 9, 12, 16, dtype=torch.float32)

    out_ref = F.conv2d(x, w, bias=b, stride=1, padding=1)
    out_def = mps_deform_conv2d(x, offset, w, bias=b, stride=1, padding=1, mask=mask)
    assert torch.allclose(out_ref, out_def, atol=1e-4)


def test_streaming_chunked_eraser_preserves_contiguous_context(tmp_path: Path) -> None:
    from open_vivid_dub.providers.erase_neural import _StreamingROISubEraser

    w, h, fps, n_frames = 320, 240, 24, 60
    vid_path = tmp_path / "moving.mp4"
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Shifting background brightness so static borrow does NOT short-circuit
        bg = np.full((h, w, 3), 50 + (i * 2) % 100, dtype=np.uint8)
        cv2.rectangle(bg, (250, 10), (305, 34), (10, 220, 220), -1)  # protected logo
        if 8 <= i <= 52:
            cv2.rectangle(bg, (60, 180), (260, 210), (255, 255, 255), -1)
        frames.append(bg)
    _write_h264_video(vid_path, frames, fps=fps)

    doc = SubtitleMaskDoc(
        provider="mock",
        video_path=str(vid_path),
        width=w,
        height=h,
        fps=float(fps),
        events=[
            SubtitleMaskEvent(
                event_id="sub_0001",
                start_sec=8 / fps,
                end_sec=52 / fps,
                start_frame=8,
                end_frame=52,
                bbox=BBox(x1=60, y1=180, x2=260, y2=210),
                text="chunked",
                category="subtitle",
            )
        ],
        elapsed_sec=0.0,
    )

    recorded_chunks: list[tuple[int, int, int]] = []

    class _MockChunkEraser(_StreamingROISubEraser):
        name = "mock_chunk"

        def _inpaint_roi_sequence(
            self,
            roi_frames: list[np.ndarray],
            roi_mask: np.ndarray,
            *,
            clean_before_rois: list[np.ndarray],
            clean_after_rois: list[np.ndarray],
        ) -> list[np.ndarray]:
            recorded_chunks.append(
                (len(clean_before_rois), len(roi_frames), len(clean_after_rois))
            )
            return [cv2.inpaint(f, roi_mask, 3, cv2.INPAINT_TELEA) for f in roi_frames]

    eraser = _MockChunkEraser(frame_margin=1, ctx_clean_frames=4, max_chunk_frames=24)
    res = eraser.erase(vid_path, doc, tmp_path / "out")
    assert Path(res.clean_video_path).exists()
    # Event frames 7..53 (47 frames) with max_chunk=24 -> split into >= 2 chunks with context
    assert len(recorded_chunks) >= 2
    assert recorded_chunks[0][0] > 0  # first chunk gets clean frames before event
    assert recorded_chunks[1][0] == 4  # second chunk gets contiguous erased frames from chunk 1
    assert recorded_chunks[-1][2] > 0  # final chunk gets clean frames after event
