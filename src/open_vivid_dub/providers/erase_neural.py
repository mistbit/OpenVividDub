"""Neural ROI hard-subtitle erasers (`lama_mps` & pure-MPS `propainter_mps`) + shared streaming.

All erasers in Atom 07B share the same streaming bounded-memory FFmpeg decode/encode loop
(holding at most ~140 frames in RAM even on multi-hour HD videos), shot-wide static background
borrowing, per-line tight masks, and adaptive temporal-median stroke masks.

License notes for runtime-cached external weights:
- Big-LaMa (`lama_mps`): Apache License 2.0 (commercial-friendly).
- ProPainter (`propainter_mps`): NTU S-Lab License 1.0 (non-commercial research/personal use;
  downloaded at runtime into the user's cache directory and never vendored in this repo).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import types
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.providers.base import BaseSubEraser
from open_vivid_dub.providers.erase_vision import resolve_erase_cache_dir
from open_vivid_dub.schemas import BBox, EraseResult, SubtitleMaskDoc, SubtitleMaskEvent

LAMA_TORCHSCRIPT_URL = (
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
)
PROPAINTER_REPO_URL = "https://github.com/sczhou/ProPainter.git"
PROPAINTER_WEIGHT_URLS: dict[str, str] = {
    "ProPainter.pth": (
        "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth"
    ),
    "recurrent_flow_completion.pth": (
        "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/"
        "recurrent_flow_completion.pth"
    ),
    "raft-things.pth": (
        "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth"
    ),
}


def border_ring_mad(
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


def is_same_shot(frame_a: np.ndarray, frame_b: np.ndarray, mad_thresh: float = 35.0) -> bool:
    """Fast scene-cut check via downscaled frame MAD."""
    sa = cv2.resize(frame_a, (160, 90), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(frame_b, (160, 90), interpolation=cv2.INTER_AREA)
    return float(np.mean(np.abs(sa.astype(np.float32) - sb.astype(np.float32)))) < mad_thresh


def load_event_mask_override(
    ev: SubtitleMaskEvent,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Load an explicit precomputed binary stroke mask PNG attached to `ev`, if present."""
    if not ev.mask_image_path:
        return None
    p = Path(ev.mask_image_path)
    if not p.is_file():
        return None
    raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.size == 0:
        return None
    bin_m = (raw > 127).astype(np.uint8) * 255
    if bin_m.shape == (height, width):
        return bin_m

    full = np.zeros((height, width), dtype=np.uint8)
    x1 = max(0, min(width - 1, ev.bbox.x1))
    y1 = max(0, min(height - 1, ev.bbox.y1))
    x2 = max(x1 + 1, min(width, ev.bbox.x2))
    y2 = max(y1 + 1, min(height, ev.bbox.y2))
    tw, th = x2 - x1, y2 - y1
    if bin_m.shape != (th, tw):
        bin_m = (cv2.resize(bin_m, (tw, th), interpolation=cv2.INTER_NEAREST) > 127).astype(
            np.uint8
        ) * 255
    full[y1:y2, x1:x2] = bin_m
    return full


def build_event_mask(
    ev: SubtitleMaskEvent,
    width: int,
    height: int,
    *,
    pad: int = 3,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Construct tight uint8 binary mask (0/255) from explicit PNG mask or box coordinates."""
    explicit = load_event_mask_override(ev, width, height)
    if explicit is not None:
        ys, xs = np.where(explicit > 127)
        if len(xs) > 0:
            box = (
                int(xs.min()),
                int(ys.min()),
                max(int(xs.min()) + 1, int(xs.max()) + 1),
                max(int(ys.min()) + 1, int(ys.max()) + 1),
            )
            return explicit, box
        return explicit, (
            max(0, ev.bbox.x1),
            max(0, ev.bbox.y1),
            min(width, max(ev.bbox.x1 + 1, ev.bbox.x2)),
            min(height, max(ev.bbox.y1 + 1, ev.bbox.y2)),
        )

    boxes: list[BBox] = ev.line_bboxes if ev.line_bboxes else [ev.bbox]
    x1 = max(0, min(b.x1 for b in boxes) - pad)
    y1 = max(0, min(b.y1 for b in boxes) - pad)
    x2 = min(width, max(b.x2 for b in boxes) + pad)
    y2 = min(height, max(b.y2 for b in boxes) + pad)
    mask = np.zeros((height, width), dtype=np.uint8)
    for b in boxes:
        bx1, by1 = max(0, b.x1 - pad), max(0, b.y1 - pad)
        bx2, by2 = min(width, b.x2 + pad), min(height, b.y2 + pad)
        mask[by1:by2, bx1:bx2] = 255
    return mask, (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))


def _boxes_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    margin: int = 20,
) -> bool:
    """Return True if two pixel boxes intersect (with `margin` px halo for static border rings)."""
    return (
        a[0] - margin < b[2]
        and b[0] - margin < a[2]
        and a[1] - margin < b[3]
        and b[1] - margin < a[3]
    )


def refine_stroke_mask_if_transparent(
    roi_frames: list[np.ndarray],
    roi_box_mask: np.ndarray,
) -> np.ndarray:
    """Extract temporal-median stroke+outline mask for transparent subs; keep box for boxed subs.

    Preserves clean background pixels between characters/lines on transparent outlined subtitles
    while safely keeping the full tight box when subtitles sit on an opaque/translucent dark box.
    """
    if len(roi_frames) < 4 or int(roi_box_mask.sum()) == 0:
        return roi_box_mask

    idxs = np.linspace(0, len(roi_frames) - 1, min(16, len(roi_frames)), dtype=int)
    stack = np.stack([roi_frames[int(i)] for i in idxs], axis=0)
    med = np.median(stack, axis=0).astype(np.uint8)
    med_gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    med_hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)

    in_m = roi_box_mask > 127
    ring_m = (cv2.dilate(roi_box_mask, np.ones((17, 17), np.uint8)) > 127) & (~in_m)
    if np.any(ring_m) and np.any(in_m):
        in_vals = med_gray[in_m]
        ring_vals = med_gray[ring_m]
        dark_frac = float(np.mean(in_vals < 35))
        if (
            dark_frac > 0.35
            and float(np.median(ring_vals)) > float(np.percentile(in_vals, 30)) + 25.0
        ):
            return roi_box_mask

    k_top = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(med_gray, cv2.MORPH_TOPHAT, k_top)
    bright_text = (tophat > 30) | ((med_hsv[:, :, 2] > 180) & (med_hsv[:, :, 1] < 95))
    yellow_text = (med_hsv[:, :, 2] > 170) & (med_hsv[:, :, 1] > 100)
    core = (bright_text | yellow_text).astype(np.uint8) * 255
    core = cv2.bitwise_and(core, roi_box_mask)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    stroke_m = cv2.dilate(core, k_dil, iterations=1)
    stroke_m = cv2.bitwise_and(stroke_m, roi_box_mask)

    if int(stroke_m.sum()) < int(0.20 * int(roi_box_mask.sum())):
        return roi_box_mask
    return stroke_m


def compute_event_roi(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    *,
    ctx_x: int = 48,
    ctx_y: int = 44,
    min_h: int = 144,
) -> tuple[int, int, int, int]:
    """Compute generous context ROI `[rx1, ry1, rx2, ry2]` around subtitle box."""
    bx1, by1, bx2, by2 = box
    rx1 = max(0, bx1 - ctx_x)
    ry1 = max(0, by1 - ctx_y)
    rx2 = min(width, bx2 + ctx_x)
    ry2 = min(height, by2 + ctx_y)
    target_h = min(height, min_h)
    if ry2 - ry1 < target_h:
        need = target_h - (ry2 - ry1)
        ry1 = max(0, ry1 - need)
        ry2 = min(height, ry1 + target_h)
    return (rx1, ry1, max(rx1 + 1, rx2), max(ry1 + 1, ry2))


def _soft_mask_alpha(mask_u8: np.ndarray) -> np.ndarray:
    """Create `[H, W, 1]` float32 alpha equal to 1 inside mask with a smooth 2px outer feather."""
    hard = (mask_u8 > 127).astype(np.float32)
    soft = cv2.GaussianBlur(hard, (5, 5), 1.0)
    return np.maximum(soft, hard)[:, :, None]


def _download_file(url: str, dest: Path) -> Path:
    """Download a model checkpoint atomically with `curl -C -` resume fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_name(f".{dest.name}.part")
    curl = shutil.which("curl")
    if curl is not None:
        proc = subprocess.run(
            [curl, "-fL", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o", str(tmp), url],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1024:
            tmp.replace(dest)
            return dest
    # Fallback to urllib
    try:
        urllib.request.urlretrieve(url, tmp)
        if tmp.exists() and tmp.stat().st_size > 1024:
            tmp.replace(dest)
            return dest
    except Exception as exc:
        raise RuntimeError(f"Failed to download {url} -> {dest}: {exc}") from exc
    raise RuntimeError(f"Downloaded file appears empty or corrupt: {url}")


def select_torch_device(preferred: str = "auto") -> str:
    """Select best available PyTorch compute device (`mps` > `cuda` > `cpu`)."""
    import torch

    if preferred != "auto":
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def mps_deform_conv2d(
    input: Any,
    offset: Any,
    weight: Any,
    bias: Any | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: Any | None = None,
) -> Any:
    """Pure-PyTorch MPS-native implementation of `torchvision.ops.deform_conv2d`.

    Replaces CUDA/C++ deformable convolution with a single batched `F.grid_sample` + `1x1`
    grouped convolution so ProPainter runs 100% natively on Apple Silicon Metal GPU without
    `mmcv` compilation or CPU fallback stalls.
    """
    import torch
    import torch.nn.functional as F

    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)

    n, c_in, h_in, w_in = input.shape
    c_out, c_in_per_g, kh, kw = weight.shape
    groups = c_in // c_in_per_g
    k_tot = kh * kw
    _, off_ch, h_out, w_out = offset.shape
    deform_groups = off_ch // (2 * k_tot)
    c_per_dg = c_in // deform_groups

    device = input.device
    dtype = input.dtype

    ys = torch.arange(h_out, device=device, dtype=torch.float32) * stride[0] - padding[0]
    xs = torch.arange(w_out, device=device, dtype=torch.float32) * stride[1] - padding[1]
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    ky = torch.arange(kh, device=device, dtype=torch.float32) * dilation[0]
    kx = torch.arange(kw, device=device, dtype=torch.float32) * dilation[1]
    ky_g, kx_g = torch.meshgrid(ky, kx, indexing="ij")
    ky_flat = ky_g.reshape(1, 1, k_tot, 1, 1)
    kx_flat = kx_g.reshape(1, 1, k_tot, 1, 1)

    off = offset.float().view(n, deform_groups, k_tot, 2, h_out, w_out)
    sample_y = grid_y.view(1, 1, 1, h_out, w_out) + ky_flat + off[:, :, :, 0]
    sample_x = grid_x.view(1, 1, 1, h_out, w_out) + kx_flat + off[:, :, :, 1]

    norm_x = 2.0 * sample_x / max(1, w_in - 1) - 1.0
    norm_y = 2.0 * sample_y / max(1, h_in - 1) - 1.0
    sample_grid = (
        torch.stack([norm_x, norm_y], dim=-1)
        .view(n * deform_groups * k_tot, h_out, w_out, 2)
        .to(dtype)
    )

    x_dg = (
        input.view(n, deform_groups, 1, c_per_dg, h_in, w_in)
        .expand(n, deform_groups, k_tot, c_per_dg, h_in, w_in)
        .reshape(n * deform_groups * k_tot, c_per_dg, h_in, w_in)
    )
    sampled = F.grid_sample(
        x_dg, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    sampled = sampled.view(n, deform_groups, k_tot, c_per_dg, h_out, w_out)

    if mask is not None:
        sampled = sampled * mask.view(n, deform_groups, k_tot, 1, h_out, w_out)

    sampled = sampled.permute(0, 1, 3, 2, 4, 5).contiguous().view(n, c_in * k_tot, h_out, w_out)
    w_1x1 = weight.view(c_out, c_in_per_g * k_tot, 1, 1)
    return F.conv2d(sampled, w_1x1, bias=bias, stride=1, padding=0, groups=groups)


def install_mps_deform_conv_shim() -> None:
    """Install `mps_deform_conv2d` into `torchvision.ops` for MPS/CPU compatibility."""
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # type: ignore[import-untyped]

            torchvision.ops.deform_conv2d = mps_deform_conv2d
            return
        except ImportError:
            pass
        tv = types.ModuleType("torchvision")
        ops = types.ModuleType("torchvision.ops")
        ops.deform_conv2d = mps_deform_conv2d  # type: ignore[attr-defined]
        tv.ops = ops  # type: ignore[attr-defined]
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.ops"] = ops
    else:
        import torchvision  # type: ignore[import-untyped]

        torchvision.ops.deform_conv2d = mps_deform_conv2d


@dataclass
class _StreamingEventState:
    ev: SubtitleMaskEvent
    sf: int
    ef: int
    box: tuple[int, int, int, int]
    roi: tuple[int, int, int, int]
    roi_box_mask: np.ndarray
    ctx_before_start: int
    ctx_after_end: int
    has_explicit_mask: bool = False
    conflict_ranges: list[tuple[int, int]] = field(default_factory=list)
    next_f: int = 0
    captured_before: bool = False
    clean_before_rois: list[np.ndarray] = field(default_factory=list)
    clean_before_full: np.ndarray | None = None
    eff_roi_mask: np.ndarray | None = None
    done: bool = False

    def __post_init__(self) -> None:
        self.next_f = self.sf

    def is_frame_conflicting(self, frame_idx: int) -> bool:
        return any(s <= frame_idx <= e for s, e in self.conflict_ranges)


class _StreamingROISubEraser(BaseSubEraser):
    """Base streaming ROI eraser with bounded RAM (<1 GB) and shot-wide static borrow."""

    def __init__(
        self,
        *,
        extra_pad_px: int = 3,
        frame_margin: int = 2,
        crf: int = 13,
        preset: str = "veryfast",
        static_mad_thresh: float = 5.0,
        ctx_clean_frames: int = 6,
        max_chunk_frames: int = 120,
    ) -> None:
        self.extra_pad_px = extra_pad_px
        self.frame_margin = frame_margin
        self.crf = crf
        self.preset = preset
        self.static_mad_thresh = static_mad_thresh
        self.ctx_clean_frames = ctx_clean_frames
        self.max_chunk_frames = max(24, max_chunk_frames)

    def _inpaint_roi_sequence(
        self,
        roi_frames: list[np.ndarray],
        roi_mask: np.ndarray,
        *,
        clean_before_rois: list[np.ndarray],
        clean_after_rois: list[np.ndarray],
    ) -> list[np.ndarray]:
        raise NotImplementedError

    def _prepare_model(self) -> None:
        """Optional hook to warm up weights before streaming starts."""

    def _release_device_cache(self) -> None:
        """Optional hook to free GPU caches between clips."""

    def erase(
        self,
        video_path: Path,
        mask_doc: SubtitleMaskDoc,
        output_dir: Path,
        *,
        mode: Literal["fast", "clean"] = "fast",
        watermark_eraser: _StreamingROISubEraser | None = None,
    ) -> EraseResult:
        t0 = time.perf_counter()
        vpath = video_path.resolve()
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        mask_path = out_dir / "subtitle_masks.json"
        mask_path.write_text(mask_doc.model_dump_json(indent=2), encoding="utf-8")
        out_video = out_dir / "clean_video.mp4"

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for erasure: {vpath}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or mask_doc.fps or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        target_events = sorted(
            (e for e in mask_doc.events if e.category in {"subtitle", "watermark"}),
            key=lambda e: (e.start_frame, e.end_frame),
        )
        sub_count = sum(1 for e in target_events if e.category == "subtitle")
        wm_count = sum(1 for e in target_events if e.category == "watermark")

        if sub_count > 0 or (wm_count > 0 and watermark_eraser is None):
            self._prepare_model()
        if wm_count > 0 and watermark_eraser is not None:
            watermark_eraser._prepare_model()

        states: list[_StreamingEventState] = []
        max_f_idx = max(0, total_frames - 1) if total_frames > 0 else 10**9
        for ev in target_events:
            margin = 0 if ev.category == "watermark" else self.frame_margin
            sf = max(0, ev.start_frame - margin)
            ef = min(max_f_idx, ev.end_frame + margin)
            if ef < sf:
                continue
            full_mask, box = build_event_mask(ev, width, height, pad=self.extra_pad_px)
            roi = compute_event_roi(box, width, height)
            rx1, ry1, rx2, ry2 = roi
            has_explicit = bool(ev.mask_image_path and Path(ev.mask_image_path).is_file())
            states.append(
                _StreamingEventState(
                    ev=ev,
                    sf=sf,
                    ef=ef,
                    box=box,
                    roi=roi,
                    roi_box_mask=full_mask[ry1:ry2, rx1:rx2].copy(),
                    ctx_before_start=max(0, sf - self.ctx_clean_frames - 2),
                    ctx_after_end=min(max_f_idx, ef + self.ctx_clean_frames + 2),
                    has_explicit_mask=has_explicit,
                )
            )

        # Compute per-state spatial conflict frame ranges so a top-right watermark never blocks
        # static clean background borrowing for bottom subtitles.
        for st in states:
            st.conflict_ranges = [
                (other.sf, other.ef) for other in states if _boxes_overlap(st.box, other.box)
            ]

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
        buf: dict[int, np.ndarray] = {}
        pending: list[_StreamingEventState] = list(states)
        next_write_f = 0

        def process_event_slice(
            st: _StreamingEventState, slice_end: int, *, final_slice: bool
        ) -> None:
            rx1, ry1, rx2, ry2 = st.roi
            fids = [f for f in range(st.next_f, slice_end + 1) if f in buf]
            if not fids:
                st.next_f = slice_end + 1
                if final_slice:
                    st.done = True
                return

            # Gather clean frames right after the event on the final slice
            clean_after_rois: list[np.ndarray] = []
            clean_after_full: np.ndarray | None = None
            if final_slice:
                last_ev_frame = buf[fids[-1]]
                for cf in range(st.ef + 1, st.ctx_after_end + 1):
                    if (
                        cf in buf
                        and not st.is_frame_conflicting(cf)
                        and is_same_shot(buf[cf], last_ev_frame)
                    ):
                        if clean_after_full is None:
                            clean_after_full = buf[cf]
                        clean_after_rois.append(buf[cf][ry1:ry2, rx1:rx2].copy())
                        if len(clean_after_rois) >= self.ctx_clean_frames:
                            break
                    else:
                        break

            # Build/reuse refined stroke-vs-box mask for this event
            if st.eff_roi_mask is None:
                if st.has_explicit_mask or st.ev.category == "watermark":
                    st.eff_roi_mask = st.roi_box_mask
                else:
                    sample_rois = [buf[f][ry1:ry2, rx1:rx2] for f in fids]
                    st.eff_roi_mask = refine_stroke_mask_if_transparent(
                        sample_rois, st.roi_box_mask
                    )
            eff_mask = st.eff_roi_mask
            soft_m = _soft_mask_alpha(eff_mask)

            # Static clean background borrow first (zero GPU cost, lossless background)
            clean_refs: list[np.ndarray] = []
            if st.clean_before_full is not None:
                clean_refs.append(st.clean_before_full)
            if clean_after_full is not None:
                clean_refs.append(clean_after_full)

            need_fids: list[int] = []
            borrowed_in_slice: set[int] = set()
            for f in fids:
                borrowed = False
                if clean_refs:
                    best_ref = min(
                        clean_refs,
                        key=lambda r: border_ring_mad(buf[f], r, st.box, ring=10),
                    )
                    if border_ring_mad(buf[f], best_ref, st.box, ring=10) < self.static_mad_thresh:
                        ref_roi = best_ref[ry1:ry2, rx1:rx2].astype(np.float32)
                        orig_roi = buf[f][ry1:ry2, rx1:rx2].astype(np.float32)
                        buf[f][ry1:ry2, rx1:rx2] = np.clip(
                            ref_roi * soft_m + orig_roi * (1.0 - soft_m), 0, 255
                        ).astype(np.uint8)
                        borrowed = True
                        borrowed_in_slice.add(f)
                if not borrowed:
                    need_fids.append(f)

            if need_fids:
                # Split into contiguous temporal runs so optical flow never jumps across gaps
                runs: list[list[int]] = [[need_fids[0]]]
                for f in need_fids[1:]:
                    if f == runs[-1][-1] + 1:
                        runs[-1].append(f)
                    else:
                        runs.append([f])

                active_eraser = (
                    watermark_eraser
                    if (st.ev.category == "watermark" and watermark_eraser is not None)
                    else self
                )

                for run in runs:
                    r_start, r_end = run[0], run[-1]
                    if r_start == st.sf:
                        run_before_rois = list(st.clean_before_rois)
                    else:
                        run_before_rois = []
                        for cf in range(
                            r_start - 1, max(-1, r_start - self.ctx_clean_frames - 1), -1
                        ):
                            is_clean_prev = (
                                (cf < st.sf and not st.is_frame_conflicting(cf))
                                or (st.sf <= cf < st.next_f)
                                or (cf in borrowed_in_slice)
                            )
                            if (
                                cf in buf
                                and is_clean_prev
                                and is_same_shot(buf[cf], buf[r_start])
                            ):
                                run_before_rois.append(buf[cf][ry1:ry2, rx1:rx2].copy())
                            else:
                                break
                        run_before_rois.reverse()

                    run_after_rois: list[np.ndarray] = []
                    if r_end == st.ef and final_slice:
                        run_after_rois = list(clean_after_rois)
                    else:
                        for cf in range(r_end + 1, r_end + self.ctx_clean_frames + 1):
                            is_clean_next = cf in borrowed_in_slice or (
                                final_slice and cf > st.ef and not st.is_frame_conflicting(cf)
                            )
                            if cf in buf and is_clean_next and is_same_shot(buf[cf], buf[r_end]):
                                run_after_rois.append(buf[cf][ry1:ry2, rx1:rx2].copy())
                            else:
                                break

                    roi_seq = [buf[f][ry1:ry2, rx1:rx2].copy() for f in run]
                    preds = active_eraser._inpaint_roi_sequence(
                        roi_seq,
                        eff_mask,
                        clean_before_rois=run_before_rois,
                        clean_after_rois=run_after_rois,
                    )
                    for f, pred in zip(run, preds, strict=True):
                        orig_roi = buf[f][ry1:ry2, rx1:rx2].astype(np.float32)
                        buf[f][ry1:ry2, rx1:rx2] = np.clip(
                            pred.astype(np.float32) * soft_m + orig_roi * (1.0 - soft_m),
                            0,
                            255,
                        ).astype(np.uint8)

            st.next_f = slice_end + 1
            if final_slice:
                st.done = True
                st.clean_before_full = None
                st.clean_before_rois.clear()

        def flush_ready(cur_fidx: int) -> None:
            nonlocal next_write_f
            if pending:
                min_pinned = min(
                    (
                        max(st.ctx_before_start, st.next_f - self.ctx_clean_frames)
                        if st.captured_before
                        else st.ctx_before_start
                    )
                    for st in pending
                )
            else:
                min_pinned = cur_fidx + 1
            while next_write_f < min_pinned and next_write_f in buf:
                enc_proc.stdin.write(buf.pop(next_write_f).tobytes())  # type: ignore[union-attr]
                next_write_f += 1

        fidx = 0
        try:
            while True:
                raw_buf = dec_proc.stdout.read(frame_bytes)
                if len(raw_buf) < frame_bytes:
                    break
                # Fast zero-copy passthrough when no pending event pins this frame
                if not pending or fidx < min(st.ctx_before_start for st in pending):
                    if next_write_f == fidx and not buf:
                        enc_proc.stdin.write(raw_buf)
                        next_write_f += 1
                        fidx += 1
                        continue

                buf[fidx] = np.frombuffer(raw_buf, dtype=np.uint8).reshape(height, width, 3).copy()

                # Capture clean-before context when arriving at each event's start frame
                for st in pending:
                    if not st.captured_before and fidx >= st.sf:
                        rx1, ry1, rx2, ry2 = st.roi
                        start_frame = buf[st.sf]
                        before_rois: list[np.ndarray] = []
                        before_full: np.ndarray | None = None
                        for cf in range(st.sf - 1, st.ctx_before_start - 1, -1):
                            if (
                                cf in buf
                                and not st.is_frame_conflicting(cf)
                                and is_same_shot(buf[cf], start_frame)
                            ):
                                if before_full is None:
                                    before_full = buf[cf].copy()
                                before_rois.append(buf[cf][ry1:ry2, rx1:rx2].copy())
                                if len(before_rois) >= self.ctx_clean_frames:
                                    break
                            else:
                                break
                        before_rois.reverse()
                        st.clean_before_rois = before_rois
                        st.clean_before_full = before_full
                        st.captured_before = True

                # Process any event whose context window completed OR whose chunk hit max_chunk
                for st in list(pending):
                    if st.done:
                        continue
                    st_max_chunk = (
                        watermark_eraser.max_chunk_frames
                        if (st.ev.category == "watermark" and watermark_eraser is not None)
                        else self.max_chunk_frames
                    )
                    if fidx >= st.ctx_after_end:
                        process_event_slice(st, st.ef, final_slice=True)
                    elif fidx >= st.next_f + st_max_chunk - 1 and st.ef > fidx:
                        # Process bounded chunk early to keep RAM < 1 GB on very long events
                        process_event_slice(st, fidx, final_slice=False)

                pending = [st for st in pending if not st.done]
                flush_ready(fidx)
                fidx += 1

            # EOF: finish any remaining pending events up to last decoded frame
            last_f = fidx - 1
            for st in list(pending):
                if not st.done:
                    process_event_slice(st, min(st.ef, last_f), final_slice=True)
            pending.clear()
            while next_write_f <= last_f:
                if next_write_f in buf:
                    enc_proc.stdin.write(buf.pop(next_write_f).tobytes())
                next_write_f += 1
        finally:
            self._release_device_cache()
            if watermark_eraser is not None:
                watermark_eraser._release_device_cache()
            dec_proc.stdout.close()
            dec_proc.wait()
            enc_proc.stdin.close()
            stderr_bytes = enc_proc.stderr.read() if enc_proc.stderr else b""
            ret = enc_proc.wait()
            if ret != 0:
                raise RuntimeError(
                    f"FFmpeg encode failed during Atom 07 erase ({self.name}): "
                    f"{stderr_bytes.decode()[:400]}"
                )

        wm_prov_name = (
            (watermark_eraser.name if watermark_eraser is not None else self.name)
            if wm_count > 0
            else None
        )
        res = EraseResult(
            provider=self.name,
            mode=mode,
            watermark_provider=wm_prov_name,
            erased_watermarks=wm_count,
            input_video_path=str(vpath),
            mask_doc_path=str(mask_path),
            clean_video_path=str(out_video),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            estimated_cost_cny=0.0,
        )
        (out_dir / "erase_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res


class LaMaMPSSubEraser(_StreamingROISubEraser):
    """Balanced local GPU neural eraser: shot-wide static borrow + batched ROI Big-LaMa.

    Runs natively on Apple Silicon Metal GPU (`mps`), CUDA, or CPU using Apache-2.0 Big-LaMa
    TorchScript weights (~196 MB, auto-cached on first run). Eliminates OpenCV Telea's
    bowtie smear artifacts while preserving 100% of non-mask pixels.
    """

    def __init__(
        self,
        *,
        device: str = "auto",
        roi_scale: float = 0.85,
        batch_size: int = 4,
        extra_pad_px: int = 3,
        frame_margin: int = 2,
        crf: int = 13,
        preset: str = "veryfast",
        model_path: Path | None = None,
    ) -> None:
        super().__init__(
            extra_pad_px=extra_pad_px,
            frame_margin=frame_margin,
            crf=crf,
            preset=preset,
        )
        self.name = "lama_mps"
        self.preferred_device = device
        self.roi_scale = max(0.5, min(1.0, roi_scale))
        self.batch_size = max(1, batch_size)
        self._model_path = model_path
        self._device: str | None = None
        self._model: Any | None = None

    def _ensure_model(self) -> tuple[Any, str]:
        if self._model is not None and self._device is not None:
            return self._model, self._device
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required for `lama_mps`. Run `uv sync --extra separate --extra erase`."
            ) from exc

        ckpt = self._model_path or (resolve_erase_cache_dir() / "lama" / "big-lama.pt")
        ckpt = _download_file(LAMA_TORCHSCRIPT_URL, ckpt)
        dev = select_torch_device(self.preferred_device)
        model = torch.jit.load(str(ckpt), map_location="cpu").eval().to(dev)
        self._model = model
        self._device = dev
        return model, dev

    def _prepare_model(self) -> None:
        self._ensure_model()

    def _release_device_cache(self) -> None:
        if self._device == "mps":
            import torch

            torch.mps.empty_cache()
        elif self._device == "cuda":
            import torch

            torch.cuda.empty_cache()

    def _inpaint_roi_sequence(
        self,
        roi_frames: list[np.ndarray],
        roi_mask: np.ndarray,
        *,
        clean_before_rois: list[np.ndarray],
        clean_after_rois: list[np.ndarray],
    ) -> list[np.ndarray]:
        del clean_before_rois, clean_after_rois
        import torch

        model, dev = self._ensure_model()
        oh, ow = roi_frames[0].shape[:2]
        # Keep compact ROIs (e.g. corner watermarks) at full resolution for crisp edges
        eff_scale = 1.0 if (oh * ow <= 85_000) else self.roi_scale
        sh = max(32, int(round(oh * eff_scale)) // 8 * 8)
        sw = max(32, int(round(ow * eff_scale)) // 8 * 8)
        m_small = (cv2.resize(roi_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127).astype(
            np.float32
        )
        tm_base = torch.from_numpy(m_small).unsqueeze(0).unsqueeze(0).to(dev)

        # Static-ROI deduplication: identify keyframes whose unmasked context actually changed
        unmasked = roi_mask <= 127
        has_unmasked = bool(np.any(unmasked))
        key_indices: list[int] = []
        frame_to_key: list[int] = []
        last_key_u: np.ndarray | None = None
        for idx, f in enumerate(roi_frames):
            if has_unmasked and last_key_u is not None:
                cur_u = f[unmasked].astype(np.float32)
                diff = np.abs(cur_u - last_key_u)
                if float(np.mean(diff)) < 1.5 and float(np.percentile(diff, 95)) < 5.0:
                    frame_to_key.append(len(key_indices) - 1)
                    continue
                last_key_u = cur_u
            elif has_unmasked:
                last_key_u = f[unmasked].astype(np.float32)
            frame_to_key.append(len(key_indices))
            key_indices.append(idx)

        key_preds: list[np.ndarray] = []
        prev_raw: np.ndarray | None = None
        prev_pred: np.ndarray | None = None
        for i in range(0, len(key_indices), self.batch_size):
            batch_idxs = key_indices[i : i + self.batch_size]
            chunk = [roi_frames[k] for k in batch_idxs]
            rgbs = [
                cv2.resize(
                    cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (sw, sh), interpolation=cv2.INTER_AREA
                )
                for f in chunk
            ]
            ti = (
                torch.from_numpy(np.stack(rgbs, axis=0).astype(np.float32) / 255.0)
                .permute(0, 3, 1, 2)
                .to(dev)
            )
            tm = tm_base.expand(len(chunk), -1, -1, -1)
            with torch.no_grad():
                out_t = model(ti, tm).clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy() * 255.0
            for raw_bgr, out_rgb in zip(chunk, out_t, strict=True):
                pred_bgr = cv2.cvtColor(
                    cv2.resize(
                        np.clip(out_rgb, 0, 255).astype(np.uint8),
                        (ow, oh),
                        interpolation=cv2.INTER_LINEAR,
                    ),
                    cv2.COLOR_RGB2BGR,
                ).astype(np.float32)
                raw_f = raw_bgr.astype(np.float32)
                if prev_raw is not None and prev_pred is not None:
                    if float(np.mean(np.abs(raw_f - prev_raw))) < 10.0:
                        pred_bgr = 0.78 * pred_bgr + 0.22 * prev_pred
                prev_raw = raw_f
                prev_pred = pred_bgr
                key_preds.append(np.clip(pred_bgr, 0, 255).astype(np.uint8))

        return [key_preds[k] for k in frame_to_key]


class ProPainterMPSSubEraser(_StreamingROISubEraser):
    """Cinema-grade local GPU video eraser: shot-wide static borrow + pure-MPS ROI ProPainter.

    Uses RAFT optical flow + recurrent flow completion (fp32 for zero NaN) + bidirectional
    pixel/feature propagation + Sparse Video Transformer (fp16) strictly over the cropped
    subtitle ROI, with `mps_deform_conv2d` replacing `torchvision.ops.deform_conv2d` so
    ProPainter runs 100% natively on Apple Silicon Metal GPU (~0.9 GB unified memory).

    Note: External `sczhou/ProPainter` code and v0.1.0 weights (~189 MB) are cached at runtime
    under the user's cache directory and are governed by NTU S-Lab License 1.0 (non-commercial).
    """

    def __init__(
        self,
        *,
        device: str = "auto",
        roi_scale: float = 0.75,
        raft_iter: int = 6,
        chunk_t: int = 12,
        overlap: int = 2,
        subvideo_len: int = 90,
        extra_pad_px: int = 3,
        frame_margin: int = 2,
        crf: int = 13,
        preset: str = "veryfast",
    ) -> None:
        super().__init__(
            extra_pad_px=extra_pad_px,
            frame_margin=frame_margin,
            crf=crf,
            preset=preset,
            max_chunk_frames=subvideo_len,
        )
        self.name = "propainter_mps"
        self.preferred_device = device
        self.roi_scale = max(0.5, min(1.0, roi_scale))
        self.raft_iter = max(4, raft_iter)
        self.chunk_t = max(6, chunk_t)
        self.overlap = max(0, min(overlap, chunk_t - 2))
        self.subvideo_len = max(30, subvideo_len)
        self._device: str | None = None
        self._models: tuple[Any, Any, Any] | None = None

    def _ensure_propainter_repo_and_weights(self) -> tuple[Path, Path]:
        cache_root = resolve_erase_cache_dir() / "propainter"
        repo_dir = cache_root / "repo"
        weights_dir = cache_root / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)

        if not (repo_dir / "model" / "propainter.py").exists():
            git_bin = shutil.which("git")
            if git_bin is None:
                raise RuntimeError("`git` is required to fetch ProPainter inference modules.")
            tmp_repo = cache_root / f".repo_tmp_{os.getpid()}"
            if tmp_repo.exists():
                shutil.rmtree(tmp_repo, ignore_errors=True)
            proc = subprocess.run(
                [git_bin, "clone", "--depth", "1", PROPAINTER_REPO_URL, str(tmp_repo)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                shutil.rmtree(tmp_repo, ignore_errors=True)
                raise RuntimeError(f"Failed to clone ProPainter repo: {proc.stderr[:300]}")
            if repo_dir.exists():
                shutil.rmtree(repo_dir, ignore_errors=True)
            tmp_repo.replace(repo_dir)

        for fname, url in PROPAINTER_WEIGHT_URLS.items():
            _download_file(url, weights_dir / fname)

        return repo_dir, weights_dir

    def _ensure_models(self) -> tuple[tuple[Any, Any, Any], str]:
        if self._models is not None and self._device is not None:
            return self._models, self._device
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required for `propainter_mps`. "
                "Run `uv sync --extra separate --extra erase`."
            ) from exc

        repo_dir, weights_dir = self._ensure_propainter_repo_and_weights()
        dev_str = select_torch_device(self.preferred_device)
        dev = torch.device(dev_str)

        install_mps_deform_conv_shim()
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        from model.modules.flow_comp_raft import RAFT_bi  # type: ignore[import-not-found]
        from model.propainter import InpaintGenerator  # type: ignore[import-not-found]
        from model.recurrent_flow_completion import (  # type: ignore[import-not-found]
            RecurrentFlowCompleteNet,
        )

        fix_raft = RAFT_bi(str(weights_dir / "raft-things.pth"), dev)
        fix_flow = RecurrentFlowCompleteNet(str(weights_dir / "recurrent_flow_completion.pth"))
        fix_flow.eval().to(dev)
        for p in fix_flow.parameters():
            p.requires_grad = False

        gen_model = InpaintGenerator(model_path=str(weights_dir / "ProPainter.pth")).eval().to(dev)
        if dev_str in {"mps", "cuda"}:
            gen_model = gen_model.half()

        self._models = (fix_raft, fix_flow, gen_model)
        self._device = dev_str
        return self._models, dev_str

    def _prepare_model(self) -> None:
        self._ensure_models()

    def _release_device_cache(self) -> None:
        if self._device == "mps":
            import torch

            torch.mps.empty_cache()
        elif self._device == "cuda":
            import torch

            torch.cuda.empty_cache()

    def _run_window(
        self,
        seq_rois: list[np.ndarray],
        seq_masks: list[np.ndarray],
    ) -> list[np.ndarray]:
        import torch

        (fix_raft, fix_flow, gen_model), dev_str = self._ensure_models()
        dev = torch.device(dev_str)
        t_len = len(seq_rois)
        if t_len < 2:
            return [
                cv2.inpaint(f, m, 3, cv2.INPAINT_TELEA)
                for f, m in zip(seq_rois, seq_masks, strict=True)
            ]

        oh, ow = seq_rois[0].shape[:2]
        # RAFT's 4-level correlation pyramid requires height >= 128 (divisible by 8) to avoid NaNs.
        sh = max(128, int(round(oh * self.roi_scale)) // 8 * 8)
        sw = max(128, int(round(ow * self.roi_scale)) // 8 * 8)
        if oh < 128:
            sh = 128
            sw = max(128, int(round(ow * (128.0 / max(1, oh)))) // 8 * 8)

        rgbs = [
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (sw, sh), interpolation=cv2.INTER_AREA)
            for f in seq_rois
        ]
        k3 = np.ones((3, 3), np.uint8)
        ms = [
            cv2.dilate(
                (cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8),
                k3,
                iterations=1,
            )
            for m in seq_masks
        ]
        frames_t = (
            torch.from_numpy(np.stack(rgbs, axis=0).astype(np.float32) / 255.0)
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(dev)
            * 2.0
            - 1.0
        )
        m_t = (
            torch.from_numpy(np.stack(ms, axis=0).astype(np.float32))
            .unsqueeze(1)
            .unsqueeze(0)
            .to(dev)
        )

        use_half = dev_str in {"mps", "cuda"}
        with torch.no_grad():
            ff_l, fb_l = [], []
            for f in range(0, t_len, 16):
                ef = min(t_len, f + 16)
                seg = frames_t[:, f:ef] if f == 0 else frames_t[:, f - 1 : ef]
                if seg.size(1) < 2:
                    continue
                fl_f, fl_b = fix_raft(seg, iters=self.raft_iter)
                ff_l.append(fl_f)
                fb_l.append(fl_b)
            gt_flows = (torch.cat(ff_l, dim=1), torch.cat(fb_l, dim=1))

            # Keep RecurrentFlowCompleteNet in fp32 for numerical stability
            pred_flows, _ = fix_flow.forward_bidirect_flow(gt_flows, m_t)
            pred_flows = fix_flow.combine_flow(gt_flows, pred_flows, m_t)

            if use_half:
                f_g = frames_t.half()
                m_g = m_t.half()
                pf_g = (pred_flows[0].half(), pred_flows[1].half())
            else:
                f_g, m_g, pf_g = frames_t, m_t, pred_flows

            pi, um = gen_model.img_propagation(f_g * (1.0 - m_g), pf_g, m_g, "nearest")
            uf = f_g * (1.0 - m_g) + pi.view(1, t_len, 3, sh, sw) * m_g
            um = um.view(1, t_len, 1, sh, sw)

            comp: list[np.ndarray | None] = [None] * t_len
            wts = [0.0] * t_len
            clean_ids = [i for i in range(t_len) if int(ms[i].sum()) == 0]
            step_t = max(1, self.chunk_t - self.overlap)
            for s in range(0, t_len, step_t):
                e = min(t_len, s + self.chunk_t)
                nids = list(range(s, e))
                if len(nids) < 2:
                    nids = list(range(max(0, t_len - self.chunk_t), t_len))
                rids: list[int] = []
                if clean_ids:
                    for ci in (clean_ids[0], clean_ids[len(clean_ids) // 2], clean_ids[-1]):
                        if ci not in nids and ci not in rids:
                            rids.append(ci)
                for ri in range(0, t_len, max(10, t_len // 5)):
                    if ri not in nids and ri not in rids:
                        rids.append(ri)
                    if len(rids) >= 6:
                        break
                idx_all = nids + rids
                sel_f = (pf_g[0][:, nids[:-1]], pf_g[1][:, nids[:-1]])
                pred = gen_model(uf[:, idx_all], sel_f, m_g[:, idx_all], um[:, idx_all], len(nids))
                pred_np = (
                    ((pred.view(-1, 3, sh, sw).float() + 1.0) / 2.0)
                    .clamp(0.0, 1.0)
                    .cpu()
                    .permute(0, 2, 3, 1)
                    .numpy()
                    * 255.0
                )
                for k, fid in enumerate(nids):
                    m_np = ms[fid][:, :, None].astype(np.float32)
                    ic = pred_np[k] * m_np + rgbs[fid].astype(np.float32) * (1.0 - m_np)
                    comp[fid] = ic if comp[fid] is None else comp[fid] + ic
                    wts[fid] += 1.0
                if e >= t_len:
                    break

        self._release_device_cache()
        outs: list[np.ndarray] = []
        for fid in range(t_len):
            avg = np.nan_to_num(comp[fid] / max(1.0, wts[fid]))  # type: ignore[operator]
            rb = cv2.cvtColor(
                cv2.resize(
                    np.clip(avg, 0, 255).astype(np.uint8),
                    (ow, oh),
                    interpolation=cv2.INTER_LINEAR,
                ),
                cv2.COLOR_RGB2BGR,
            )
            c = seq_rois[fid].copy()
            c[seq_masks[fid] > 127] = rb[seq_masks[fid] > 127]
            outs.append(c)
        return outs

    def _inpaint_roi_sequence(
        self,
        roi_frames: list[np.ndarray],
        roi_mask: np.ndarray,
        *,
        clean_before_rois: list[np.ndarray],
        clean_after_rois: list[np.ndarray],
    ) -> list[np.ndarray]:
        empty_m = np.zeros_like(roi_mask)
        seq_rois = clean_before_rois + roi_frames + clean_after_rois
        seq_masks = (
            [empty_m] * len(clean_before_rois)
            + [roi_mask] * len(roi_frames)
            + [empty_m] * len(clean_after_rois)
        )
        preds = self._run_window(seq_rois, seq_masks)
        off = len(clean_before_rois)
        return preds[off : off + len(roi_frames)]
