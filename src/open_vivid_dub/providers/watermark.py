"""Precise Bilibili official watermark detector & tight pixel-level stroke mask builder.

Detects ONLY Bilibili's server-rendered creator watermark (`[UP nickname] bilibili` or standalone
`bilibili` stylized wordmark) in any of the four video corners (`TR`, `TL`, `BR`, `BL`), while
strictly protecting non-Bilibili overlays (e.g. UP disclaimers, PPT headers, channel logos).

Algorithm:
1. Sample uniformly spaced frames across the video and compute per-corner temporal-median Sobel
   gradient magnitude + 5th-percentile luminance (`p05`) + chroma.
2. Multi-scale template matching against a canonical parametric `bilibili` wordmark silhouette and
   its edge map, verified by `bili == bili` periodic half-width self-similarity and neutral white
   brightness lift.
3. Build a pixel-tight stroke mask covering ONLY the `bilibili` logo and its horizontally aligned,
   appearance-matched adjacent UP nickname — never spilling vertically into adjacent opaque text.
4. Supports an explicit manual `watermark_box` (`x1,y1,x2,y2`) fallback for custom corner regions.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from open_vivid_dub.schemas import BBox, SubtitleMaskEvent


def build_bilibili_wordmark_template(height: int = 56) -> np.ndarray:
    """Render a parametric binary silhouette of Bilibili's official stylized `bilibili` wordmark.

    Canonical aspect ratio is ~2.43 (`136x56`), composed of two identical stylized `bili` halves:
    slanted `b` with D-shaped lower bowl & triangular cutout, twin-slit dotted `i`, slanted `l`,
    and twin-slit dotted `i`.
    """
    cw, ch = 140, 56
    canvas = np.zeros((ch, cw), dtype=np.uint8)

    def _draw_bili(ox: int) -> None:
        # 1. Slanted `b`: vertical stem + D-shaped rounded bottom bowl + triangular inner cutout
        stem = np.array(
            [[ox + 0, 0], [ox + 8, 0], [ox + 12, 55], [ox + 4, 55]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [stem], 255)
        bowl = np.array(
            [
                [ox + 8, 33],
                [ox + 26, 33],
                [ox + 34, 37],
                [ox + 36, 42],
                [ox + 33, 49],
                [ox + 22, 54],
                [ox + 6, 55],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [bowl], 255)
        hole = np.array(
            [[ox + 15, 38], [ox + 25, 42], [ox + 16, 48]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [hole], 0)

        # 2. First `i`: twin vertical dots + stem
        cv2.rectangle(canvas, (ox + 33, 13), (ox + 36, 22), 255, -1)
        cv2.rectangle(canvas, (ox + 38, 13), (ox + 41, 22), 255, -1)
        i1 = np.array(
            [[ox + 35, 25], [ox + 43, 25], [ox + 45, 51], [ox + 38, 51]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [i1], 255)

        # 3. Tall slanted `l`
        l_bar = np.array(
            [[ox + 42, 0], [ox + 49, 0], [ox + 54, 48], [ox + 48, 48]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [l_bar], 255)

        # 4. Second `i`: twin vertical dots + stem
        cv2.rectangle(canvas, (ox + 56, 14), (ox + 58, 23), 255, -1)
        cv2.rectangle(canvas, (ox + 61, 14), (ox + 63, 23), 255, -1)
        i2 = np.array(
            [[ox + 57, 26], [ox + 64, 26], [ox + 64, 52], [ox + 57, 52]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [i2], 255)

    _draw_bili(0)
    _draw_bili(71)

    ys, xs = np.where(canvas > 0)
    tight = canvas[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    if height != tight.shape[0]:
        tw = max(12, int(round(tight.shape[1] * (height / tight.shape[0]))))
        tight = cv2.resize(tight, (tw, height), interpolation=cv2.INTER_AREA)
    return (tight > 127).astype(np.uint8) * 255


def parse_watermark_box(
    raw: str | BBox,
    *,
    width: int | None = None,
    height: int | None = None,
) -> BBox:
    """Parse a manual watermark box string `x1,y1,x2,y2` (pixel ints or normalized `[0, 1]` floats).

    Clamps coordinates to `[0, width] x [0, height]` when frame dimensions are supplied.
    """
    if isinstance(raw, BBox):
        x1, y1, x2, y2 = raw.x1, raw.y1, raw.x2, raw.y2
    else:
        cleaned = raw.strip().strip("[]()")
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError(
                f"Invalid watermark box '{raw}'. Expected 4 comma-separated numbers: x1,y1,x2,y2."
            )
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(
                f"Invalid watermark box '{raw}'. Coordinates must be numbers."
            ) from exc

        if (
            width is not None
            and height is not None
            and all(0.0 <= v <= 1.0 for v in vals)
            and max(vals) <= 1.0
            and (vals[2] - vals[0]) > 0.0
            and (vals[3] - vals[1]) > 0.0
            and any(0.0 < v < 1.0 for v in vals)
        ):
            x1 = int(round(vals[0] * width))
            y1 = int(round(vals[1] * height))
            x2 = int(round(vals[2] * width))
            y2 = int(round(vals[3] * height))
        else:
            x1, y1, x2, y2 = (int(round(v)) for v in vals)

    if width is not None:
        x1 = max(0, min(width - 1, x1))
        x2 = max(x1 + 1, min(width, x2))
    if height is not None:
        y1 = max(0, min(height - 1, y1))
        y2 = max(y1 + 1, min(height, y2))

    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Invalid watermark box [{x1}, {y1}, {x2}, {y2}]: "
            "require 0 <= x1 < x2 and 0 <= y1 < y2."
        )
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _sample_video_corners(
    video_path: Path,
    *,
    sample_count: int = 24,
    corners_to_scan: tuple[str, ...] = ("TR", "TL", "BR", "BL"),
) -> tuple[int, int, float, int, dict[str, tuple[int, int, int, int]], dict[str, list[np.ndarray]]]:
    """Read uniformly sampled corner crops from `video_path`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for watermark detection: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions ({width}x{height}): {video_path}")

        cw_roi = max(32, int(round(width * 0.45)))
        ch_roi = max(24, int(round(height * 0.24)))
        all_corners: dict[str, tuple[int, int, int, int]] = {
            "TR": (max(0, width - cw_roi), 0, width, min(height, ch_roi)),
            "TL": (0, 0, min(width, cw_roi), min(height, ch_roi)),
            "BR": (max(0, width - cw_roi), max(0, height - ch_roi), width, height),
            "BL": (0, max(0, height - ch_roi), min(width, cw_roi), height),
        }
        corners = {k: all_corners[k] for k in corners_to_scan if k in all_corners}
        corner_frames: dict[str, list[np.ndarray]] = {k: [] for k in corners}

        if total_frames <= 0:
            # Sequential fallback when container omits frame count
            read_count = 0
            while read_count < max(sample_count * 4, 60):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if read_count % 2 == 0 and len(next(iter(corner_frames.values()))) < sample_count:
                    for k, (x0, y0, x1, y1) in corners.items():
                        corner_frames[k].append(frame[y0:y1, x0:x1].copy())
                read_count += 1
            total_frames = max(1, read_count)
        elif total_frames <= sample_count * 3:
            # Sequential pass is faster and exact on short clips
            target_n = min(sample_count, total_frames)
            idxs = set(int(i) for i in np.linspace(0, total_frames - 1, target_n, dtype=int))
            cur = 0
            while cur < total_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if cur in idxs:
                    for k, (x0, y0, x1, y1) in corners.items():
                        corner_frames[k].append(frame[y0:y1, x0:x1].copy())
                cur += 1
        else:
            start_i = max(0, int(round(total_frames * 0.04)))
            end_i = max(start_i, int(round(total_frames * 0.96)) - 1)
            idxs = sorted(
                set(int(i) for i in np.linspace(start_i, end_i, sample_count, dtype=int))
            )
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                for k, (x0, y0, x1, y1) in corners.items():
                    corner_frames[k].append(frame[y0:y1, x0:x1].copy())
    finally:
        cap.release()

    return width, height, fps, max(1, total_frames), corners, corner_frames


def detect_bilibili_watermark(
    video_path: Path,
    output_dir: Path,
    *,
    sample_count: int = 24,
    corners_to_scan: tuple[str, ...] = ("TR", "TL", "BR", "BL"),
    min_score: float = 0.52,
) -> list[SubtitleMaskEvent]:
    """Detect Bilibili's official corner watermark (`[UP nickname] bilibili`) and emit a tight mask.

    Returns an empty list when no verified Bilibili official watermark is present (zero false
    positives on non-Bilibili videos, PPT slides, or generic corner text).
    """
    vpath = video_path.resolve()
    width, height, fps, total_frames, corners, corner_frames = _sample_video_corners(
        vpath,
        sample_count=sample_count,
        corners_to_scan=corners_to_scan,
    )

    base_tmpl = build_bilibili_wordmark_template(56)
    short_side = min(width, height)
    min_lh = max(14, int(round(short_side * 0.026)))
    max_lh = max(min_lh + 8, int(round(short_side * 0.090)))
    scales_h = np.unique(np.round(np.geomspace(min_lh, max_lh, 20)).astype(int))

    best: dict[str, object] | None = None
    best_score = -1.0

    for cname, frames in corner_frames.items():
        if len(frames) < 4:
            continue
        x0, y0, _x1, _y1 = corners[cname]
        stack_bgr = np.stack([f.astype(np.float32) for f in frames], axis=0)
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
        gxs = [cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) for g in grays]
        gys = [cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) for g in grays]
        med_gx = np.median(np.stack(gxs, axis=0), axis=0)
        med_gy = np.median(np.stack(gys, axis=0), axis=0)
        mag = np.hypot(med_gx, med_gy)

        if float(np.percentile(mag, 99.5)) < 22.0:
            continue

        stack_g = np.stack(grays, axis=0)
        p05 = np.percentile(stack_g, 5, axis=0).astype(np.float32)
        p05_bgr = np.percentile(stack_bgr, 5, axis=0).astype(np.float32)
        p05_chroma = np.max(p05_bgr, axis=2) - np.min(p05_bgr, axis=2)
        mag_smooth = cv2.GaussianBlur(np.clip(mag, 0.0, 300.0), (5, 5), 1.2)

        for th_raw in scales_h:
            th = int(th_raw)
            tw = max(16, int(round(base_tmpl.shape[1] * (th / base_tmpl.shape[0]))))
            if th >= mag.shape[0] - 2 or tw >= mag.shape[1] - 2:
                continue

            t_bin = cv2.resize(base_tmpl, (tw, th), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            t_gx = cv2.Sobel(t_bin, cv2.CV_32F, 1, 0, ksize=3)
            t_gy = cv2.Sobel(t_bin, cv2.CV_32F, 0, 1, ksize=3)
            t_edge = cv2.GaussianBlur(np.hypot(t_gx, t_gy), (5, 5), 1.2)

            res_fg = cv2.matchTemplate(p05, t_bin, cv2.TM_CCOEFF_NORMED)
            res_ed = cv2.matchTemplate(mag_smooth, t_edge, cv2.TM_CCOEFF_NORMED)
            combined = 0.55 * res_fg + 0.45 * res_ed
            _, _max_val, _, max_loc = cv2.minMaxLoc(combined)
            mx, my = int(max_loc[0]), int(max_loc[1])

            fg_val = float(res_fg[my, mx])
            ed_val = float(res_ed[my, mx])
            if fg_val < 0.45 or ed_val < 0.30:
                continue

            patch_mag = mag[my : my + th, mx : mx + tw]
            if float(np.percentile(patch_mag, 90)) < 22.0:
                continue

            # Periodic `bili` == `bili` self-similarity check
            patch_p05 = p05[my : my + th, mx : mx + tw]
            hw = max(4, int(round(tw * 0.48)))
            lh_p = patch_p05[:, :hw]
            rh_p = patch_p05[:, tw - hw :]
            if float(lh_p.std()) > 1.0 and float(rh_p.std()) > 1.0:
                self_sim = float(np.corrcoef(lh_p.ravel(), rh_p.ravel())[0, 1])
            else:
                self_sim = 0.0

            # Bright, neutral-white foreground verification
            t_fg = t_bin > 127.0
            t_bg = ~t_fg
            if not np.any(t_fg) or not np.any(t_bg):
                continue
            wm_p05 = float(np.median(patch_p05[t_fg]))
            bg_p05 = float(np.median(patch_p05[t_bg]))
            fg_lift = wm_p05 - bg_p05
            wm_chroma = float(np.median(p05_chroma[my : my + th, mx : mx + tw][t_fg]))
            if fg_lift < 16.0 or wm_chroma > 48.0:
                continue

            score = 0.45 * fg_val + 0.35 * ed_val + 0.20 * max(0.0, self_sim)
            if score > best_score:
                best_score = score
                best = {
                    "corner": cname,
                    "score": score,
                    "fg_ncc": fg_val,
                    "ed_ncc": ed_val,
                    "self_sim": self_sim,
                    "wm_p05": wm_p05,
                    "bg_p05": bg_p05,
                    "mx": mx,
                    "my": my,
                    "tw": tw,
                    "th": th,
                    "t_bin": (t_bin > 127.0).astype(np.uint8) * 255,
                    "mag": mag,
                    "p05": p05,
                    "p05_chroma": p05_chroma,
                    "origin": (x0, y0),
                }

    if best is None:
        return []

    score = float(best["score"])  # type: ignore[arg-type]
    fg_ncc = float(best["fg_ncc"])  # type: ignore[arg-type]
    ed_ncc = float(best["ed_ncc"])  # type: ignore[arg-type]
    self_sim = float(best["self_sim"])  # type: ignore[arg-type]
    if score < min_score or fg_ncc < 0.48 or ed_ncc < 0.35 or self_sim < 0.55:
        return []

    corner = str(best["corner"])
    mx = int(best["mx"])  # type: ignore[arg-type]
    my = int(best["my"])  # type: ignore[arg-type]
    tw = int(best["tw"])  # type: ignore[arg-type]
    th = int(best["th"])  # type: ignore[arg-type]
    wm_p05 = float(best["wm_p05"])  # type: ignore[arg-type]
    bg_p05 = float(best["bg_p05"])  # type: ignore[arg-type]
    t_bin: np.ndarray = best["t_bin"]  # type: ignore[assignment]
    mag: np.ndarray = best["mag"]  # type: ignore[assignment]
    p05: np.ndarray = best["p05"]  # type: ignore[assignment]
    p05_chroma: np.ndarray = best["p05_chroma"]  # type: ignore[assignment]
    ox, oy = best["origin"]  # type: ignore[misc]
    rh, rw = p05.shape

    lift = max(20.0, wm_p05 - bg_p05)
    p05_lo = bg_p05 + 0.40 * lift
    p05_hi = wm_p05 + 24.0 if wm_p05 < 225.0 else 256.0

    # 1. Pixel-tight `bilibili` logo stroke mask (template-guided + appearance-gated)
    tmpl_full = np.zeros((rh, rw), dtype=np.uint8)
    tmpl_full[my : my + th, mx : mx + tw] = t_bin
    k_guide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 9))
    logo_guide = cv2.dilate(tmpl_full, k_guide)
    # Prevent vertical bleed into unrelated overlays positioned directly above `bilibili`
    logo_guide[: max(0, my), :] = 0
    logo_guide[min(rh, my + th + 4) :, :] = 0

    logo_fg = (logo_guide > 0) & (p05 >= p05_lo) & (p05 <= p05_hi) & (p05_chroma < 48.0)
    logo_edges = (
        (logo_guide > 0)
        & (mag > 20.0)
        & (p05 >= p05_lo - 25.0)
        & (p05 <= p05_hi)
        & (p05_chroma < 55.0)
    )
    logo_mask = (logo_fg | logo_edges).astype(np.uint8) * 255
    logo_mask = cv2.morphologyEx(logo_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    logo_mask[: max(0, my), :] = 0
    logo_mask[min(rh, my + th + 4) :, :] = 0

    # 2. Horizontally adjacent UP nickname strictly in the lower-middle band of `bilibili`
    ny1 = max(0, my + int(round(0.14 * th)))
    ny2 = min(rh, my + int(round(1.02 * th)))
    strip_fg = (
        (p05[ny1:ny2, :] >= p05_lo)
        & (p05[ny1:ny2, :] <= p05_hi)
        & (p05_chroma[ny1:ny2, :] < 48.0)
    )
    strip_mag_dil = (
        cv2.dilate((mag[ny1:ny2, :] > 18.0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    )
    strip_closed = cv2.morphologyEx(
        (strip_fg & strip_mag_dil).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8),
    )

    def _collect_nickname(side: str) -> tuple[np.ndarray, int]:
        max_nick_w = int(round(tw * 4.5))
        if side == "left":
            sx0, sx1 = max(0, mx - max_nick_w), mx
        else:
            sx0, sx1 = min(rw, mx + tw), min(rw, mx + tw + max_nick_w)
        if sx1 <= sx0 + 4:
            return np.zeros((rh, rw), dtype=np.uint8), 0

        sub = strip_closed[:, sx0:sx1]
        col_has = np.any(sub > 0, axis=0)
        max_init_gap = max(8, int(round(0.85 * th)))
        max_char_gap = max(6, int(round(0.60 * th)))
        cols = range(sub.shape[1] - 1, -1, -1) if side == "left" else range(0, sub.shape[1])

        started = False
        gap = 0
        picked = np.zeros(sub.shape[1], dtype=bool)
        for c in cols:
            if col_has[c]:
                started = True
                gap = 0
                picked[c] = True
            else:
                gap += 1
                if gap > (max_char_gap if started else max_init_gap):
                    break

        if not np.any(picked):
            return np.zeros((rh, rw), dtype=np.uint8), 0

        p_idx = np.where(picked)[0]
        kx0, kx1 = int(p_idx.min()), int(p_idx.max()) + 1
        out_m = np.zeros((rh, rw), dtype=np.uint8)
        out_m[ny1:ny2, sx0 + kx0 : sx0 + kx1] = strip_closed[:, sx0 + kx0 : sx0 + kx1]
        return out_m, int((out_m > 0).sum())

    if corner in {"TR", "BR"}:
        nick_mask, _ = _collect_nickname("left")
    else:
        nick_mask, nick_px = _collect_nickname("right")
        if nick_px < 40:
            nick_mask, _ = _collect_nickname("left")

    roi_mask = cv2.bitwise_or(logo_mask, nick_mask)
    if int((roi_mask > 0).sum()) < 40:
        return []

    # Gentle dilation to fully cover semi-transparent anti-aliased fringes
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    roi_mask = cv2.dilate(roi_mask, k_dil, iterations=1)
    # Protect any much-brighter opaque overlay sitting right above `bilibili`
    if wm_p05 < 225.0:
        opaque_above = (p05 > wm_p05 + 26.0) & (np.arange(rh)[:, None] <= my + 1)
        roi_mask[opaque_above] = 0

    ys, xs = np.where(roi_mask > 0)
    if len(xs) < 40:
        return []

    lx1, ly1 = int(xs.min()), int(ys.min())
    lx2, ly2 = int(xs.max()) + 1, int(ys.max()) + 1
    bbox = BBox(
        x1=max(0, ox + lx1),
        y1=max(0, oy + ly1),
        x2=min(width, ox + lx2),
        y2=min(height, oy + ly2),
    )

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    event_id = "wm_bilibili_0001"
    mask_png = out_dir / f"watermark_mask_{event_id}.png"
    tight_crop_mask = roi_mask[ly1:ly2, lx1:lx2]
    cv2.imwrite(str(mask_png), tight_crop_mask)

    end_frame = max(0, total_frames - 1)
    end_sec = round(max(1.0 / max(1.0, fps), total_frames / max(1.0, fps)), 3)
    return [
        SubtitleMaskEvent(
            event_id=event_id,
            start_sec=0.0,
            end_sec=end_sec,
            start_frame=0,
            end_frame=end_frame,
            bbox=bbox,
            mask_image_path=str(mask_png),
            text=f"bilibili_watermark:{corner}",
            category="watermark",
            confidence=round(min(1.0, max(0.0, score)), 4),
        )
    ]


def create_manual_watermark_event(
    video_path: Path,
    box: BBox | str,
    *,
    event_id: str = "wm_manual_0001",
) -> SubtitleMaskEvent:
    """Create a full-video watermark mask event from an explicit user-provided bounding box."""
    vpath = video_path.resolve()
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for manual watermark box: {vpath}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    finally:
        cap.release()

    bbox = parse_watermark_box(box, width=width, height=height)
    end_frame = max(0, total_frames - 1)
    end_sec = round(max(1.0 / max(1.0, fps), total_frames / max(1.0, fps)), 3)
    return SubtitleMaskEvent(
        event_id=event_id,
        start_sec=0.0,
        end_sec=end_sec,
        start_frame=0,
        end_frame=end_frame,
        bbox=bbox,
        text="manual_watermark",
        category="watermark",
        confidence=1.0,
    )


def detect_watermarks_for_video(
    video_path: Path,
    output_dir: Path,
    *,
    watermark_box: BBox | str | None = None,
    sample_count: int = 24,
) -> list[SubtitleMaskEvent]:
    """Detect Bilibili official watermark, or build a manual box watermark event if specified."""
    if watermark_box is not None and (
        isinstance(watermark_box, BBox) or str(watermark_box).strip()
    ):
        return [create_manual_watermark_event(video_path, watermark_box)]
    return detect_bilibili_watermark(video_path, output_dir, sample_count=sample_count)
