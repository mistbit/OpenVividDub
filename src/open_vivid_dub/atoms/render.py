"""Atom 08 (`render`): Resolution-adaptive ASS/SRT typography & VideoToolbox/x264 video render."""

from __future__ import annotations

import platform
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from open_vivid_dub.atoms.ingest import probe_media
from open_vivid_dub.evals.render_eval import evaluate_render
from open_vivid_dub.lang import is_cjk_lang
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    AlignedDoc,
    AlignedSegment,
    AtomEvalResult,
    RenderResult,
    SubtitleStyle,
    TranslatedDoc,
)


@dataclass(slots=True)
class SubtitleCue:
    """Single non-overlapping, line-wrapped subtitle cue ready for SRT/ASS serialization."""

    index: int
    start_sec: float
    end_sec: float
    lines: list[str]
    secondary_lines: list[str] | None = None


def _format_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_ass_ts(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100.0)))
    hrs, rem = divmod(cs_total, 360_000)
    mins, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r", "")
        .replace("\n", " ")
        .strip()
    )


def _escape_ffmpeg_filter_path(path: Path) -> str:
    s = str(path.resolve()).replace("\\", "/")
    for ch in ("'", ":", "[", "]"):
        s = s.replace(ch, f"\\{ch}")
    return s


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_SPLIT_PUNCT = set("，。！？；、：")
_NO_LINE_START_PUNCT = set("，。！？；、：,.!?;:）】》」』")


def _is_cjk_heavy(text: str) -> bool:
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return cjk > len(text) * 0.25


def _line_cpl(is_cjk: bool, *, is_portrait: bool, is_secondary: bool = False) -> int:
    """Choose visual characters-per-line budget by script width, orientation, and track role."""
    if is_secondary:
        if is_cjk:
            return 13 if is_portrait else 21
        return 30 if is_portrait else 50
    if is_cjk:
        return 14 if is_portrait else 24
    return 26 if is_portrait else 42


def _resolve_ass_font_name(configured_font: str, cues: list[SubtitleCue]) -> str:
    """Upgrade default `Arial` to a CJK-capable system font when cues contain CJK text."""
    has_cjk = any(
        _CJK_CHAR_RE.search(ln)
        for cue in cues
        for ln in (*cue.lines, *(cue.secondary_lines or ()))
    )
    if has_cjk and configured_font.strip().lower() == "arial":
        sys_name = platform.system()
        if sys_name == "Darwin":
            return "Hiragino Sans GB"
        if sys_name == "Windows":
            return "Microsoft YaHei"
        return "Noto Sans CJK SC"
    return configured_font


def _wrap_balanced_lines(text: str, *, max_chars_per_line: int, max_lines: int) -> list[str]:
    """Wrap text cleanly into at most `max_lines` visually balanced lines."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars_per_line or max_lines <= 1:
        return [clean]

    if _is_cjk_heavy(clean):
        n_lines = min(
            max_lines, max(1, (len(clean) + max_chars_per_line - 1) // max_chars_per_line)
        )
        target = (len(clean) + n_lines - 1) // n_lines
        if n_lines == 2:
            radius = max(2, len(clean) // 5)
            lo = max(1, target - radius)
            hi = min(len(clean) - 1, target + radius)
            punct_cuts = [
                pos
                for pos in range(lo, hi + 1)
                if clean[pos - 1] in _CJK_SPLIT_PUNCT
                and clean[pos] not in _NO_LINE_START_PUNCT
                and pos <= max_chars_per_line
                and (len(clean) - pos) <= max_chars_per_line
            ]
            if punct_cuts:
                cut = min(punct_cuts, key=lambda pos: abs(pos - target))
            else:
                cut = target
                if cut < len(clean) and clean[cut] in _NO_LINE_START_PUNCT:
                    if (
                        cut + 1 < len(clean)
                        and clean[cut + 1] not in _NO_LINE_START_PUNCT
                        and (cut + 1) <= max_chars_per_line
                    ):
                        cut += 1
                    elif cut - 1 >= 1 and (len(clean) - (cut - 1)) <= max_chars_per_line:
                        cut -= 1
            lines = [clean[:cut], clean[cut:]]
            return [ln.strip() for ln in lines if ln.strip()]

        lines = [clean[i : i + target] for i in range(0, len(clean), target)]
        if len(lines) > max_lines:
            lines = [*lines[: max_lines - 1], "".join(lines[max_lines - 1 :])]
        return [ln.strip() for ln in lines if ln.strip()]

    words = clean.split(" ")
    if len(words) == 1:
        return [clean]

    # Greedy balanced wrap targeting `total_len / needed_lines`
    needed_lines = min(
        max_lines, max(2, (len(clean) + max_chars_per_line - 1) // max_chars_per_line)
    )
    target_w = min(max_chars_per_line, max(12, int(len(clean) / needed_lines) + 4))

    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add_len = len(w) + (1 if cur else 0)
        if cur and cur_len + add_len > target_w and len(lines) < max_lines - 1:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add_len
    if cur:
        lines.append(" ".join(cur))
    return lines[:max_lines]


def _split_long_text_chunks(text: str, *, max_cue_chars: int) -> list[str]:
    """Split an overly long sentence into natural punctuation/word chunks <= `max_cue_chars`."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean or len(clean) <= max_cue_chars:
        return [clean] if clean else []

    if _is_cjk_heavy(clean):
        parts = [p.strip() for p in re.split(r"(?<=[。！？；，、])", clean) if p.strip()]
    else:
        parts = [p.strip() for p in re.split(r"(?<=[.!?;,—])\s+", clean) if p.strip()]

    chunks: list[str] = []
    buf = ""
    for part in parts:
        sep = "" if _is_cjk_heavy(clean) else " "
        cand = f"{buf}{sep}{part}".strip() if buf else part
        if len(cand) <= max_cue_chars:
            buf = cand
            continue
        if buf:
            chunks.append(buf)
            buf = ""
        if len(part) <= max_cue_chars:
            buf = part
        else:
            # Split long clause evenly on words (or characters for CJK)
            if _is_cjk_heavy(part):
                n_sub = max(2, (len(part) + max_cue_chars - 1) // max_cue_chars)
                step = (len(part) + n_sub - 1) // n_sub
                for i in range(0, len(part), step):
                    chunks.append(part[i : i + step])
            else:
                words = part.split(" ")
                w_buf: list[str] = []
                w_len = 0
                for w in words:
                    add = len(w) + (1 if w_buf else 0)
                    if w_buf and w_len + add > max_cue_chars:
                        chunks.append(" ".join(w_buf))
                        w_buf = [w]
                        w_len = len(w)
                    else:
                        w_buf.append(w)
                        w_len += add
                if w_buf:
                    buf = " ".join(w_buf)
    if buf:
        chunks.append(buf)
    return chunks or [clean]


def _segments_from_doc(doc: AlignedDoc | TranslatedDoc) -> list[AlignedSegment]:
    if isinstance(doc, AlignedDoc):
        return list(doc.segments)
    return [
        AlignedSegment(
            segment_id=s.segment_id,
            speaker_id=s.speaker_id,
            start_sec=s.start_sec,
            end_sec=s.end_sec,
            source_text=s.source_text,
            translated_text=s.translated_text,
            applied_speed_ratio=1.0,
        )
        for s in doc.segments
    ]


def build_subtitle_cues(
    doc: AlignedDoc | TranslatedDoc,
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
    min_gap_sec: float = 0.02,
) -> list[SubtitleCue]:
    """Convert aligned segments into strictly non-overlapping, max-line-safe subtitle cues."""
    st = style or SubtitleStyle()
    is_portrait = height > width
    primary_max_lines = 1 if st.bilingual else st.max_lines

    segs = sorted(_segments_from_doc(doc), key=lambda s: (s.start_sec, s.end_sec))
    cues: list[SubtitleCue] = []
    prev_end = 0.0

    for seg in segs:
        txt = seg.translated_text.strip()
        if not txt:
            continue
        start_s = max(prev_end + min_gap_sec if cues else 0.0, float(seg.start_sec))
        end_s = max(start_s + 0.25, float(seg.end_sec))

        primary_is_cjk = is_cjk_lang(doc.target_lang) or _is_cjk_heavy(txt)
        primary_cpl = _line_cpl(primary_is_cjk, is_portrait=is_portrait, is_secondary=False)
        primary_max_chars = max(10 if primary_is_cjk else 18, primary_cpl * primary_max_lines)

        chunks = _split_long_text_chunks(txt, max_cue_chars=primary_max_chars)
        src_txt = seg.source_text.strip()
        sec_is_cjk = is_cjk_lang(doc.source_lang) or _is_cjk_heavy(src_txt)
        sec_cpl = _line_cpl(sec_is_cjk, is_portrait=is_portrait, is_secondary=True)
        src_chunks = (
            _split_long_text_chunks(src_txt, max_cue_chars=sec_cpl)
            if (st.bilingual and src_txt)
            else []
        )

        total_chars = sum(max(1, len(c)) for c in chunks)
        span = end_s - start_s
        cursor = start_s

        for idx_c, chunk in enumerate(chunks):
            frac = max(1, len(chunk)) / max(1, total_chars)
            c_end = end_s if idx_c == len(chunks) - 1 else min(end_s, cursor + span * frac)
            if idx_c < len(chunks) - 1:
                c_end = max(cursor + 0.15, c_end - min_gap_sec)
            wrapped = _wrap_balanced_lines(
                chunk, max_chars_per_line=primary_cpl, max_lines=primary_max_lines
            )
            sec_lines: list[str] | None = None
            if st.bilingual and src_chunks:
                src_idx = min(len(src_chunks) - 1, int(idx_c * len(src_chunks) / len(chunks)))
                sec_lines = _wrap_balanced_lines(
                    src_chunks[src_idx], max_chars_per_line=sec_cpl, max_lines=1
                )

            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_sec=round(cursor, 3),
                    end_sec=round(max(cursor + 0.15, c_end), 3),
                    lines=wrapped,
                    secondary_lines=sec_lines,
                )
            )
            cursor = c_end + min_gap_sec
            prev_end = cues[-1].end_sec

    # Final safety pass: enforce strictly monotonic non-overlapping cues (`overlap_count == 0`)
    for i in range(1, len(cues)):
        if cues[i].start_sec < cues[i - 1].end_sec + 0.01:
            cues[i - 1].end_sec = round(
                max(cues[i - 1].start_sec + 0.10, cues[i].start_sec - 0.02), 3
            )
            if cues[i].start_sec < cues[i - 1].end_sec:
                cues[i].start_sec = round(cues[i - 1].end_sec + 0.01, 3)
                if cues[i].end_sec <= cues[i].start_sec:
                    cues[i].end_sec = round(cues[i].start_sec + 0.15, 3)

    return cues


def write_srt_file(cues: list[SubtitleCue], srt_path: Path) -> Path:
    """Serialize cues to standard UTF-8 SubRip (`.srt`) format."""
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for cue in cues:
        body = "\n".join(cue.lines)
        if cue.secondary_lines:
            body = f"{body}\n" + "\n".join(cue.secondary_lines)
        ts_line = f"{_format_srt_ts(cue.start_sec)} --> {_format_srt_ts(cue.end_sec)}"
        blocks.append(f"{cue.index}\n{ts_line}\n{body}\n")
    srt_path.write_text("\n".join(blocks), encoding="utf-8")
    return srt_path


def write_ass_file(
    cues: list[SubtitleCue],
    ass_path: Path,
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
    box_backdrop: bool = False,
) -> Path:
    """Serialize cues to resolution-adaptive ASS with PlayResX/PlayResY scaling (480p-4K)."""
    st = style or SubtitleStyle()
    ass_path.parent.mkdir(parents=True, exist_ok=True)

    is_portrait = height > width
    ref_dim = width if is_portrait else height
    scale = ref_dim / 1080.0
    font_size = max(18, int(round(st.font_size_1080p * scale * (1.05 if is_portrait else 1.0))))
    sec_font_size = max(14, int(round(font_size * 0.78)))
    outline = round(max(1.2, st.outline_width * scale), 2)
    shadow = round(max(0.5, st.shadow_depth * scale), 2)
    margin_h = max(20, int(round(width * (0.06 if is_portrait else 0.05))))
    # Portrait short dramas keep subtitles comfortably above TikTok/Reels bottom UI safe zone
    eff_margin_v_ratio = max(st.margin_v_ratio, 0.12) if is_portrait else st.margin_v_ratio
    margin_v = max(16, int(round(height * eff_margin_v_ratio)))
    border_style = 3 if box_backdrop else 1
    back_color = "&H66000000" if box_backdrop else st.back_color
    font_name = _resolve_ass_font_name(st.font_name, cues)

    header = "\n".join(
        [
            "[Script Info]",
            "Title: OpenVividDub Adaptive Subtitles",
            "ScriptType: v4.00+",
            "WrapStyle: 0",
            "ScaledBorderAndShadow: yes",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: Default,{font_name},{font_size},{st.primary_color},&H000000FF,"
                f"{st.outline_color},{back_color},-1,0,0,0,100,100,0,0,"
                f"{border_style},{outline},{shadow},2,{margin_h},{margin_h},{margin_v},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    lines_out = [header]
    for cue in cues:
        primary_txt = r"\N".join(_escape_ass_text(ln) for ln in cue.lines)
        if cue.secondary_lines:
            sec_txt = r"\N".join(_escape_ass_text(ln) for ln in cue.secondary_lines)
            full_txt = f"{primary_txt}\\N{{\\fs{sec_font_size}\\c&H00D8F3FF&}}{sec_txt}"
        else:
            full_txt = primary_txt
        lines_out.append(
            f"Dialogue: 0,{_format_ass_ts(cue.start_sec)},{_format_ass_ts(cue.end_sec)},"
            f"Default,,0,0,0,,{full_txt}"
        )

    ass_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return ass_path


def _adaptive_videotoolbox_bitrate(
    width: int,
    height: int,
    *,
    src_bitrate_bps: int | None = None,
) -> str:
    pixels = width * height
    if pixels >= 3840 * 2160 * 0.8:
        min_kbps, cap_kbps = 6000, 22000
    elif pixels >= 1920 * 1080 * 0.8:
        min_kbps, cap_kbps = 2500, 10000
    elif pixels >= 1280 * 720 * 0.8:
        min_kbps, cap_kbps = 1200, 5500
    else:
        min_kbps, cap_kbps = 800, 2500

    if src_bitrate_bps is not None and src_bitrate_bps > 0:
        target_kbps = int(round((src_bitrate_bps / 1000.0) * 1.8))
        clamped = max(min_kbps, min(cap_kbps, target_kbps))
        return f"{clamped}k"
    return f"{cap_kbps}k"


def render(
    video_path: Path,
    output_dir: Path,
    *,
    audio_path: Path | None = None,
    aligned_doc: AlignedDoc | TranslatedDoc | Path | None = None,
    style: SubtitleStyle | None = None,
    burn_subtitles: bool = False,
    box_backdrop: bool = False,
    prefer_hardware_encoder: bool = True,
    video_bitrate: str | None = None,
    source_bitrate_bps: int | None = None,
    output_filename: str = "final_dubbed.mp4",
) -> RenderResult:
    """Atom 08: Generate adaptive SRT/ASS subtitles and render final MP4 with A/V sync."""
    t0 = time.perf_counter()
    vpath = video_path.resolve()
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / output_filename

    info = probe_media(vpath)
    if info.video is None:
        raise ValueError(f"Input media has no video stream for Atom 08 render: {vpath}")
    width, height = info.video.width, info.video.height
    vid_dur = info.video.duration_sec or info.duration_sec
    src_bitrate_bps = (
        source_bitrate_bps if source_bitrate_bps is not None else info.video.bitrate_bps
    )
    if src_bitrate_bps is None and vid_dur > 0 and info.file_size_bytes > 0:
        est_total_bps = int((info.file_size_bytes * 8.0) / vid_dur)
        audio_bps = info.audio.bitrate_bps if info.audio and info.audio.bitrate_bps else 128_000
        src_bitrate_bps = max(200_000, est_total_bps - audio_bps)
    target_vt_bitrate = (
        video_bitrate.strip()
        if video_bitrate and video_bitrate.strip()
        else _adaptive_videotoolbox_bitrate(width, height, src_bitrate_bps=src_bitrate_bps)
    )

    # Load aligned or translated subtitle document if supplied
    sub_doc: AlignedDoc | TranslatedDoc | None = None
    if isinstance(aligned_doc, Path) and aligned_doc.exists():
        raw_txt = aligned_doc.read_text(encoding="utf-8")
        try:
            sub_doc = AlignedDoc.model_validate_json(raw_txt)
        except Exception:
            sub_doc = TranslatedDoc.model_validate_json(raw_txt)
    elif isinstance(aligned_doc, (AlignedDoc, TranslatedDoc)):
        sub_doc = aligned_doc

    srt_path: Path | None = None
    ass_path: Path | None = None
    if sub_doc is not None and sub_doc.segments:
        lang = sub_doc.target_lang
        cues = build_subtitle_cues(sub_doc, width=width, height=height, style=style)
        if cues:
            srt_path = write_srt_file(cues, out_dir / f"subtitles_{lang}.srt")
            ass_path = write_ass_file(
                cues,
                out_dir / f"subtitles_{lang}.ass",
                width=width,
                height=height,
                style=style,
                box_backdrop=box_backdrop,
            )

    ffmpeg = resolve_ffmpeg()
    has_ext_audio = audio_path is not None and audio_path.exists()
    use_ass_burn = burn_subtitles and ass_path is not None and ass_path.exists()

    def _build_cmd(video_codec: str) -> list[str]:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(vpath)]
        if has_ext_audio:
            cmd.extend(["-i", str(audio_path.resolve())])  # type: ignore[union-attr]

        cmd.extend(["-map", "0:v:0"])
        if has_ext_audio:
            cmd.extend(["-map", "1:a:0"])
        elif info.audio is not None:
            cmd.extend(["-map", "0:a:0"])

        if use_ass_burn and ass_path is not None:
            esc = _escape_ffmpeg_filter_path(ass_path)
            cmd.extend(["-vf", f"ass='{esc}'"])

        if video_codec == "copy":
            cmd.extend(["-c:v", "copy"])
        elif video_codec == "h264_videotoolbox":
            cmd.extend(
                [
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    target_vt_bitrate,
                    "-allow_sw",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )

        if has_ext_audio:
            # Pad short audio and trim cleanly to exact video duration -> drift <= 25ms
            cmd.extend(
                [
                    "-af",
                    f"apad=whole_dur={vid_dur:.6f}",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-t",
                    f"{vid_dur:.6f}",
                ]
            )
        elif info.audio is not None:
            cmd.extend(["-c:a", "copy"])

        cmd.extend(["-movflags", "+faststart", str(out_video)])
        return cmd

    codecs_to_try: list[str]
    if not use_ass_burn:
        codecs_to_try = ["copy"]
    elif prefer_hardware_encoder and platform.system() == "Darwin" and min(width, height) >= 240:
        codecs_to_try = ["h264_videotoolbox", "libx264"]
    else:
        codecs_to_try = ["libx264"]

    last_err = ""
    for codec in codecs_to_try:
        proc = subprocess.run(_build_cmd(codec), capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_video.exists() and out_video.stat().st_size > 0:
            break
        last_err = proc.stderr.strip()
    else:
        raise RuntimeError(f"FFmpeg render failed: {last_err[:400]}")

    out_info = probe_media(out_video)
    out_w = out_info.video.width if out_info.video else width
    out_h = out_info.video.height if out_info.video else height
    out_dur = out_info.duration_sec

    res = RenderResult(
        output_video_path=str(out_video),
        srt_path=str(srt_path) if srt_path else None,
        ass_path=str(ass_path) if ass_path else None,
        burned_subtitles=use_ass_burn,
        width=out_w,
        height=out_h,
        duration_sec=round(out_dur, 4),
        elapsed_sec=round(time.perf_counter() - t0, 3),
    )
    (out_dir / "render_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res


def verify_render(
    result: RenderResult | Path,
    *,
    case_id: str = "ad_hoc",
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_av_drift_ms: float = 50.0,
    max_lines: int = 2,
) -> AtomEvalResult:
    """Verify Atom 08 stream integrity, resolution match, A/V sync drift, & ASS hygiene."""
    doc = (
        RenderResult.model_validate_json(result.read_text(encoding="utf-8"))
        if isinstance(result, Path)
        else result
    )
    return evaluate_render(
        doc,
        case_id=case_id,
        expected_width=expected_width,
        expected_height=expected_height,
        max_av_drift_ms=max_av_drift_ms,
        max_lines=max_lines,
    )
