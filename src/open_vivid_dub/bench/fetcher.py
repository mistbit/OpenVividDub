"""Reproducible slice fetcher & full-truth Chinese benchmark case builder (`ovd bench fetch`).

Downloads only small slices (~35-50 MB total) from open-license sources:
  - Google FLEURS (`cmn_hans_cn` + `en_us`, parallel Mandarin speech + human English translation)
  - ByteDance Seed-TTS-Eval (`zh`, 20 zero-shot Chinese voice cloning items)
  - Blender Tears of Steel (CC-BY 3.0, HTTP-Range 45s dynamic live-action video + 50s pure BGM)

And deterministically builds 4 ground-truth benchmark cases:
  - `tc01_knowledge_clean`         (16:9 clean Mandarin talk + exact Chinese/English GT)
  - `tc02_knowledge_bgm_codeswitch` (16:9 Mandarin + real BGM + burned-in hardsub + logo + full GT)
  - `tc03_drama_dialogue_overlap`  (9:16 3-speaker Mandarin w/ overlaps + BGM + exact RTTM GT)
  - `tc05_drama_dynamic_hardsub`   (9:16 dynamic live-action + bold drama hardsubs + clean_video GT)
"""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    BBox,
    Segment,
    SubtitleMaskDoc,
    SubtitleMaskEvent,
    TranscriptDoc,
    TranslatedDoc,
    TranslatedSegment,
)

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
TOS_VIDEO_URL = "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov"
SAMPLE_RATE = 48000


@dataclass(slots=True)
class FleursItem:
    sentence_id: str
    filename: str
    zh_text: str
    en_text: str
    gender: str
    wav_path: Path


def _hf_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT).rstrip("/")


def _download_bytes(url: str, *, retries: int = 4, timeout: int = 30) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenVividDub/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def _download_file(url: str, dest: Path, *, retries: int = 4, timeout: int = 45) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    data = _download_bytes(url, retries=retries, timeout=timeout)
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def _run_ffmpeg(args: list[str], *, desc: str) -> None:
    proc = subprocess.run(
        [resolve_ffmpeg(), "-y", "-v", "error", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({desc}): {proc.stderr.strip()[-800:]}")


def _to_48k_stereo_pcm(src_audio: Path, dst_wav: Path) -> Path:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-i",
            str(src_audio),
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            str(dst_wav),
        ],
        desc=f"resample {src_audio.name}",
    )
    return dst_wav


def _read_wav_stereo_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        assert sr == SAMPLE_RATE, f"Expected {SAMPLE_RATE}Hz, got {sr}"
        assert wf.getnchannels() == 2, f"Expected stereo WAV, got {wf.getnchannels()}ch"
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr.reshape(-1, 2)


def _write_wav_stereo_f32(path: Path, samples: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return path


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2) + 1e-12))


def _normalize_rms(samples: np.ndarray, target_dbfs: float = -18.0) -> np.ndarray:
    cur = _rms(samples)
    target = 10.0 ** (target_dbfs / 20.0)
    if cur < 1e-6:
        return samples
    gain = min(target / cur, 8.0)
    return np.clip(samples * gain, -0.95, 0.95)


def fetch_fleurs_slice(
    raw_dir: Path,
    *,
    max_items: int = 30,
) -> list[FleursItem]:
    """Stream-extract only `max_items` parallel Mandarin+English utterances from FLEURS dev."""
    fleurs_dir = raw_dir / "fleurs"
    wav_dir = fleurs_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    base = _hf_endpoint()

    zh_tsv = _download_file(
        f"{base}/datasets/google/fleurs/resolve/main/data/cmn_hans_cn/dev.tsv",
        fleurs_dir / "cmn_hans_cn_dev.tsv",
    )
    en_tsv = _download_file(
        f"{base}/datasets/google/fleurs/resolve/main/data/en_us/dev.tsv",
        fleurs_dir / "en_us_dev.tsv",
    )

    en_by_id: dict[str, str] = {}
    for line in en_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            en_by_id.setdefault(parts[0], parts[2].strip())

    zh_rows: dict[str, tuple[str, str, str]] = {}
    for line in zh_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 7 and parts[0] in en_by_id:
            sid, fname, raw_zh, gender = parts[0], parts[1].strip(), parts[2].strip(), parts[6]
            zh_rows[fname] = (sid, raw_zh, gender.strip())

    existing_wavs = sorted(wav_dir.glob("*.wav"))
    if len(existing_wavs) < max_items:
        tar_url = f"{base}/datasets/google/fleurs/resolve/main/data/cmn_hans_cn/audio/dev.tar.gz"
        extracted = len(existing_wavs)
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(tar_url, headers={"User-Agent": "OpenVividDub/0.1"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                        for member in tf:
                            if not member.isfile() or not member.name.endswith(".wav"):
                                continue
                            fname = Path(member.name).name
                            if fname not in zh_rows:
                                continue
                            dest = wav_dir / fname
                            if not dest.exists():
                                fileobj = tf.extractfile(member)
                                if fileobj is not None:
                                    dest.write_bytes(fileobj.read())
                                    extracted += 1
                            if extracted >= max_items:
                                break
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if len(list(wav_dir.glob("*.wav"))) >= max_items:
                    last_err = None
                    break
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None and len(list(wav_dir.glob("*.wav"))) < 8:
            raise RuntimeError(f"Failed to stream FLEURS audio slice: {last_err}")

    items: list[FleursItem] = []
    for wav_file in sorted(wav_dir.glob("*.wav")):
        meta = zh_rows.get(wav_file.name)
        if meta is None:
            continue
        sid, raw_zh, gender = meta
        items.append(
            FleursItem(
                sentence_id=sid,
                filename=wav_file.name,
                zh_text=raw_zh,
                en_text=en_by_id[sid],
                gender=gender,
                wav_path=wav_file,
            )
        )
    return items


def fetch_seed_tts_eval_zh(datasets_dir: Path, *, max_items: int = 20) -> Path:
    """Download 20 official ByteDance Seed-TTS-Eval Chinese items (prompt + target wavs)."""
    out_dir = datasets_dir / "seed_tts_eval_zh"
    prompts_dir = out_dir / "prompt-wavs"
    wavs_dir = out_dir / "wavs"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)
    base = _hf_endpoint()

    meta_path = _download_file(
        f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/meta.lst",
        out_dir / "meta.lst",
    )

    lines = [ln.strip() for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_speaker: dict[str, list[str]] = {}
    for ln in lines:
        parts = ln.split("|")
        if len(parts) < 4:
            continue
        spk = parts[0].split("-")[0]
        by_speaker.setdefault(spk, []).append(ln)

    # First guarantee 3 speakers with >= 2 utterances each (ideal for multi-speaker tc03),
    # then fill remaining slots with diverse speakers up to `max_items`.
    selected: list[str] = []
    used_speakers: set[str] = set()
    for spk, spk_lines in by_speaker.items():
        if len(spk_lines) >= 2 and len(used_speakers) < 3:
            selected.extend(spk_lines[:2])
            used_speakers.add(spk)
    for spk, spk_lines in by_speaker.items():
        if len(selected) >= max_items:
            break
        if spk not in used_speakers:
            selected.append(spk_lines[0])
            used_speakers.add(spk)
    selected = selected[:max_items]

    records: list[dict[str, str]] = []
    for ln in selected:
        utt_id, prompt_text, rel_prompt_wav, target_text = ln.split("|")[:4]
        prompt_name = Path(rel_prompt_wav).name
        prompt_dest = prompts_dir / prompt_name
        _download_file(
            f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/{rel_prompt_wav}",
            prompt_dest,
        )
        target_dest = wavs_dir / f"{utt_id}.wav"
        _download_file(
            f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/wavs/{utt_id}.wav",
            target_dest,
        )
        records.append(
            {
                "utt_id": utt_id,
                "speaker_id": utt_id.split("-")[0],
                "prompt_text": prompt_text,
                "prompt_wav": str(prompt_dest),
                "target_text": target_text,
                "target_wav": str(target_dest),
            }
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"dataset": "seed-tts-eval-zh", "count": len(records), "items": records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def fetch_tos_video_and_bgm(raw_dir: Path) -> tuple[Path, Path, Path]:
    """Fetch 45s dynamic 16:9 + 9:16 clips and 50s pure orchestral BGM via HTTP Range."""
    tos_dir = raw_dir / "tos"
    tos_dir.mkdir(parents=True, exist_ok=True)

    clip_16x9 = tos_dir / "tos_live_16x9.mp4"
    clip_9x16 = tos_dir / "tos_live_9x16.mp4"
    bgm_wav = tos_dir / "tos_credits_bgm.wav"

    _http_reconnect_flags = [
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_on_network_error",
        "1",
    ]
    min_valid_bytes = 4096

    if not clip_16x9.exists() or clip_16x9.stat().st_size < min_valid_bytes:
        # 00:01:25 -> 45s dynamic live-action human actors, scaled/cropped to 1280x720
        _run_ffmpeg(
            [
                *_http_reconnect_flags,
                "-ss",
                "00:01:25",
                "-i",
                TOS_VIDEO_URL,
                "-t",
                "45",
                "-an",
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=24",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(clip_16x9),
            ],
            desc="extract ToS 16:9 live-action clip",
        )
        if not clip_16x9.exists() or clip_16x9.stat().st_size < min_valid_bytes:
            raise RuntimeError(f"Extracted ToS 16:9 clip is unexpectedly empty: {clip_16x9}")

    if not clip_9x16.exists() or clip_9x16.stat().st_size < min_valid_bytes:
        # Center-crop vertical 720x1280 for short-drama 9:16 cases
        _run_ffmpeg(
            [
                "-i",
                str(clip_16x9),
                "-an",
                "-vf",
                "scale=-2:1280,crop=720:1280,fps=24",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(clip_9x16),
            ],
            desc="build ToS 9:16 vertical clip",
        )

    if not bgm_wav.exists() or bgm_wav.stat().st_size < min_valid_bytes:
        # End credits (10:45-11:35): pure CC-BY orchestral soundtrack with zero spoken dialogue
        _run_ffmpeg(
            [
                *_http_reconnect_flags,
                "-ss",
                "00:10:45",
                "-i",
                TOS_VIDEO_URL,
                "-t",
                "50",
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                str(bgm_wav),
            ],
            desc="extract ToS pure orchestral BGM",
        )
        if not bgm_wav.exists() or bgm_wav.stat().st_size < min_valid_bytes:
            raise RuntimeError(f"Extracted ToS BGM WAV is unexpectedly empty: {bgm_wav}")

    return clip_16x9, clip_9x16, bgm_wav


def _format_ass_time(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    h = cs_total // 360000
    m = (cs_total % 360000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _build_ass_and_masks(
    segments: list[Segment],
    *,
    width: int,
    height: int,
    fps: float,
    drama_style: bool,
    watermark_text: str | None = None,
) -> tuple[str, list[SubtitleMaskEvent]]:
    """Generate ASS subtitle script and pixel-accurate ground-truth `SubtitleMaskEvent`s."""
    font_size = 38 if (drama_style and width <= 720) else (50 if drama_style else 36)
    # ASS colors are &HAABBGGRR
    primary_color = "&H0000EAFF" if drama_style else "&H00FFFFFF"  # bold yellow vs crisp white
    outline_color = "&H00000000"
    back_color = "&H80000000" if drama_style else "&H40000000"
    border_style = 3 if drama_style else 1  # 3 = opaque box, 1 = outline+shadow
    outline_w = 4 if drama_style else 2.5
    margin_v = int(height * (0.14 if drama_style else 0.06))

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Sub,Heiti SC,{font_size},{primary_color},&H000000FF,{outline_color},"
            f"{back_color},1,0,0,0,100,100,0,0,{border_style},{outline_w},1,2,40,40,{margin_v},1",
            "Style: Logo,Heiti SC,26,&H40FFFFFF,&H000000FF,&H40000000,&H00000000,"
            "1,0,0,0,100,100,0,0,1,1.5,0,9,30,30,24,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    lines = [header]
    mask_events: list[SubtitleMaskEvent] = []
    max_end = max((s.end_sec for s in segments), default=1.0)

    if watermark_text:
        lines.append(
            f"Dialogue: 1,0:00:00.00,{_format_ass_time(max_end)},Logo,,0,0,0,,{watermark_text}"
        )
        logo_w = min(width - 40, max(160, len(watermark_text) * 26))
        mask_events.append(
            SubtitleMaskEvent(
                event_id="logo_0001",
                start_sec=0.0,
                end_sec=round(max_end, 3),
                start_frame=0,
                end_frame=int(round(max_end * fps)),
                bbox=BBox(x1=max(0, width - logo_w - 36), y1=18, x2=width - 20, y2=62),
                text=watermark_text,
                category="logo",
                confidence=1.0,
            )
        )

    for idx, seg in enumerate(segments, start=1):
        # Wrap long Chinese lines into balanced display lines that fit safely within margins
        raw_text = seg.text.strip()
        max_chars = 13 if height > width else 22
        if len(raw_text) > max_chars:
            n_lines = max(2, (len(raw_text) + max_chars - 1) // max_chars)
            chunk = (len(raw_text) + n_lines - 1) // n_lines
            chunks = [raw_text[i : i + chunk] for i in range(0, len(raw_text), chunk)]
            display_text = r"\N".join(chunks)
            max_line_len = max(len(c) for c in chunks)
        else:
            display_text = raw_text
            n_lines = 1
            max_line_len = len(raw_text)

        lines.append(
            f"Dialogue: 0,{_format_ass_time(seg.start_sec)},{_format_ass_time(seg.end_sec)},"
            f"Sub,,0,0,0,,{display_text}"
        )

        est_w = min(width - 40, int(max_line_len * font_size * 1.08) + 28)
        est_h = int(n_lines * font_size * 1.28) + 20
        x1 = max(0, (width - est_w) // 2)
        x2 = min(width, x1 + est_w)
        y2 = max(1, height - margin_v + 8)
        y1 = max(0, y2 - est_h)

        mask_events.append(
            SubtitleMaskEvent(
                event_id=f"sub_{idx:04d}",
                start_sec=round(seg.start_sec, 3),
                end_sec=round(seg.end_sec, 3),
                start_frame=int(round(seg.start_sec * fps)),
                end_frame=int(round(seg.end_sec * fps)),
                bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                text=seg.text.strip(),
                category="subtitle",
                confidence=1.0,
            )
        )

    return "\n".join(lines) + "\n", mask_events


def _assemble_timeline_audio(
    clips: list[tuple[Path, str, str, str, float]],
    *,
    tmp_dir: Path,
    bgm_path: Path | None = None,
    bgm_gain_db: float = -14.0,
) -> tuple[np.ndarray, np.ndarray | None, list[Segment], list[TranslatedSegment]]:
    """Assemble `(wav_path, speaker_id, zh_text, en_text, gap_before_sec)` into stereo arrays."""
    if not clips:
        raise ValueError("Cannot assemble timeline audio from an empty clip list.")
    decoded: list[tuple[np.ndarray, str, str, str, float]] = []
    for idx, (wav_p, spk, zh, en, gap) in enumerate(clips):
        resampled = _to_48k_stereo_pcm(wav_p, tmp_dir / f"norm_{idx:03d}.wav")
        arr = _normalize_rms(_read_wav_stereo_f32(resampled), target_dbfs=-18.0)
        decoded.append((arr, spk, zh, en, gap))

    cursor = 0.5  # 0.5s clean lead-in
    placements: list[tuple[int, np.ndarray, Segment, TranslatedSegment]] = []
    max_sample = 0

    for idx, (arr, spk, zh, en, gap) in enumerate(decoded, start=1):
        start_sec = max(0.0, cursor + gap)
        dur_sec = len(arr) / SAMPLE_RATE
        end_sec = start_sec + dur_sec
        start_idx = int(round(start_sec * SAMPLE_RATE))
        max_sample = max(max_sample, start_idx + len(arr))
        seg_id = f"seg_{idx:04d}"
        seg = Segment(
            segment_id=seg_id,
            start_sec=round(start_sec, 3),
            end_sec=round(end_sec, 3),
            text=zh,
            speaker_id=spk,
            language="zh",
        )
        tseg = TranslatedSegment(
            segment_id=seg_id,
            start_sec=round(start_sec, 3),
            end_sec=round(end_sec, 3),
            speaker_id=spk,
            source_text=zh,
            translated_text=en,
            target_duration_sec=round(dur_sec, 3),
        )
        placements.append((start_idx, arr, seg, tseg))
        cursor = end_sec

    total_samples = max_sample + int(0.5 * SAMPLE_RATE)  # 0.5s tail
    vocals = np.zeros((total_samples, 2), dtype=np.float32)
    segments: list[Segment] = []
    tsegments: list[TranslatedSegment] = []

    for start_idx, arr, seg, tseg in placements:
        vocals[start_idx : start_idx + len(arr)] += arr
        segments.append(seg)
        tsegments.append(tseg)

    vocals = np.clip(vocals, -0.95, 0.95)
    bgm_track: np.ndarray | None = None
    if bgm_path is not None:
        raw_bgm = _normalize_rms(_read_wav_stereo_f32(bgm_path), target_dbfs=-18.0)
        if len(raw_bgm) < total_samples:
            reps = (total_samples // len(raw_bgm)) + 1
            raw_bgm = np.tile(raw_bgm, (reps, 1))
        bgm_track = raw_bgm[:total_samples] * (10.0 ** (bgm_gain_db / 20.0))

    return vocals, bgm_track, segments, tsegments


def _mux_video_audio(
    clean_video: Path,
    audio_wav: Path,
    output_mp4: Path,
    *,
    duration_sec: float,
    ass_path: Path | None = None,
) -> Path:
    args = ["-stream_loop", "-1", "-i", str(clean_video), "-i", str(audio_wav)]
    if ass_path is not None:
        escaped_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", r"\:")
        args.extend(["-vf", f"ass='{escaped_ass}'"])
    vcodec_args = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]

    args.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *vcodec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{duration_sec:.3f}",
            str(output_mp4),
        ]
    )
    _run_ffmpeg(args, desc=f"mux {output_mp4.name}")
    return output_mp4


def _write_rttm(rttm_path: Path, case_id: str, segments: list[Segment]) -> None:
    lines = [
        f"SPEAKER {case_id} 1 {s.start_sec:.3f} {s.duration_sec:.3f} "
        f"<NA> <NA> {s.speaker_id} <NA> <NA>"
        for s in segments
    ]
    rttm_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_gt_docs(
    gt_dir: Path,
    *,
    case_id: str,
    vocals_path: Path,
    duration_sec: float,
    segments: list[Segment],
    tsegments: list[TranslatedSegment],
    write_rttm: bool = False,
) -> None:
    transcript = TranscriptDoc(
        provider="ground_truth",
        source_audio_path=str(vocals_path),
        language="zh",
        duration_sec=round(duration_sec, 3),
        segments=segments,
        elapsed_sec=0.0,
    )
    (gt_dir / "transcript.json").write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    translated = TranslatedDoc(
        provider="ground_truth",
        model="human_reference",
        source_lang="zh",
        target_lang="en",
        segments=tsegments,
        elapsed_sec=0.0,
    )
    (gt_dir / "translation_en.json").write_text(
        translated.model_dump_json(indent=2), encoding="utf-8"
    )
    if write_rttm:
        _write_rttm(gt_dir / "diarization.rttm", case_id, segments)


def build_batch1_benchmarks(benchmarks_root: Path) -> dict[str, Path]:
    """Fetch Batch 1 slices and assemble `tc01`, `tc02`, `tc03`, `tc05`, and `seed_tts_eval_zh`."""
    root = benchmarks_root.resolve()
    raw_dir = root / "raw"
    datasets_dir = root / "datasets"
    tmp_dir = raw_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    fleurs_items = fetch_fleurs_slice(raw_dir, max_items=28)
    seed_manifest = fetch_seed_tts_eval_zh(datasets_dir, max_items=20)
    tos_16x9, tos_9x16, tos_bgm = fetch_tos_video_and_bgm(raw_dir)

    males = [it for it in fleurs_items if it.gender.upper() == "MALE"]
    females = [it for it in fleurs_items if it.gender.upper() == "FEMALE"]
    if len(males) < 6 or len(females) < 4:
        # Fallback if split skews
        males = fleurs_items[: len(fleurs_items) // 2]
        females = fleurs_items[len(fleurs_items) // 2 :]

    built: dict[str, Path] = {"seed_tts_eval_zh": seed_manifest}

    # --- tc01_knowledge_clean (16:9, clean Mandarin talk, no BGM, no hardsub) ---
    tc01_dir = root / "cases" / "tc01_knowledge_clean"
    tc01_gt = tc01_dir / "ground_truth"
    tc01_gt.mkdir(parents=True, exist_ok=True)
    tc01_clips = [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.45) for it in females[:4]]
    vocals1, _, segs1, tsegs1 = _assemble_timeline_audio(tc01_clips, tmp_dir=tmp_dir / "tc01")
    dur1 = len(vocals1) / SAMPLE_RATE
    v1_path = _write_wav_stereo_f32(tc01_gt / "vocals.wav", vocals1)
    _mux_video_audio(tos_16x9, v1_path, tc01_dir / "input.mp4", duration_sec=dur1)
    _write_gt_docs(
        tc01_gt,
        case_id="tc01_knowledge_clean",
        vocals_path=v1_path,
        duration_sec=dur1,
        segments=segs1,
        tsegments=tsegs1,
    )
    built["tc01_knowledge_clean"] = tc01_dir / "input.mp4"

    # --- tc02_knowledge_bgm_codeswitch (16:9 + real BGM + white hardsub + top-right Logo) ---
    tc02_dir = root / "cases" / "tc02_knowledge_bgm_codeswitch"
    tc02_gt = tc02_dir / "ground_truth"
    tc02_gt.mkdir(parents=True, exist_ok=True)
    tc02_clips = [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.4) for it in males[:4]]
    vocals2, bgm2, segs2, tsegs2 = _assemble_timeline_audio(
        tc02_clips, tmp_dir=tmp_dir / "tc02", bgm_path=tos_bgm, bgm_gain_db=-12.0
    )
    assert bgm2 is not None
    dur2 = len(vocals2) / SAMPLE_RATE
    v2_path = _write_wav_stereo_f32(tc02_gt / "vocals.wav", vocals2)
    b2_path = _write_wav_stereo_f32(tc02_gt / "bgm.wav", bgm2)
    mix2_path = _write_wav_stereo_f32(tmp_dir / "tc02_mix.wav", vocals2 + bgm2)
    # Clean video GT (exact same length & frames, without subtitles/logo)
    clean2 = _mux_video_audio(tos_16x9, mix2_path, tc02_gt / "clean_video.mp4", duration_sec=dur2)
    ass2_text, masks2 = _build_ass_and_masks(
        segs2,
        width=1280,
        height=720,
        fps=24.0,
        drama_style=False,
        watermark_text="OpenVividDub 科技",
    )
    ass2_path = tmp_dir / "tc02.ass"
    ass2_path.write_text(ass2_text, encoding="utf-8")
    _mux_video_audio(
        tos_16x9, mix2_path, tc02_dir / "input.mp4", duration_sec=dur2, ass_path=ass2_path
    )
    _write_gt_docs(
        tc02_gt,
        case_id="tc02_knowledge_bgm_codeswitch",
        vocals_path=v2_path,
        duration_sec=dur2,
        segments=segs2,
        tsegments=tsegs2,
    )
    mask_doc2 = SubtitleMaskDoc(
        provider="ground_truth",
        video_path=str(tc02_dir / "input.mp4"),
        width=1280,
        height=720,
        fps=24.0,
        events=masks2,
        elapsed_sec=0.0,
    )
    (tc02_gt / "subtitle_masks.json").write_text(
        mask_doc2.model_dump_json(indent=2), encoding="utf-8"
    )
    _ = (b2_path, clean2)
    built["tc02_knowledge_bgm_codeswitch"] = tc02_dir / "input.mp4"

    # --- tc03_drama_dialogue_overlap (9:16 3 verified speakers w/ overlaps + BGM + RTTM) ---
    tc03_dir = root / "cases" / "tc03_drama_dialogue_overlap"
    tc03_gt = tc03_dir / "ground_truth"
    tc03_gt.mkdir(parents=True, exist_ok=True)
    seed_data = json.loads(seed_manifest.read_text(encoding="utf-8"))["items"]
    # Group by true speaker_id so every turn labeled SPEAKER_0X is genuinely the same human!
    grouped: dict[str, list[dict[str, str]]] = {}
    for rec in seed_data:
        grouped.setdefault(rec["speaker_id"], []).append(rec)
    multi_spks = [recs for recs in grouped.values() if len(recs) >= 2][:3]
    s0_a, s0_b = multi_spks[0][0], multi_spks[0][1]
    s1_a, s1_b = multi_spks[1][0], multi_spks[1][1]
    s2_a, s2_b = multi_spks[2][0], multi_spks[2][1]
    tc03_clips = [
        (Path(s0_a["prompt_wav"]), "SPEAKER_00", s0_a["prompt_text"], "", 0.2),
        (Path(s1_a["prompt_wav"]), "SPEAKER_01", s1_a["prompt_text"], "", -0.45),  # interruption!
        (Path(s2_a["prompt_wav"]), "SPEAKER_02", s2_a["prompt_text"], "", 0.25),
        (Path(s0_a["target_wav"]), "SPEAKER_00", s0_a["target_text"], "", -0.40),  # 2nd overlap!
        (Path(s1_a["target_wav"]), "SPEAKER_01", s1_a["target_text"], "", 0.2),
        (Path(s2_a["target_wav"]), "SPEAKER_02", s2_a["target_text"], "", 0.2),
        (Path(s0_b["target_wav"]), "SPEAKER_00", s0_b["target_text"], "", 0.2),
        (Path(s1_b["target_wav"]), "SPEAKER_01", s1_b["target_text"], "", 0.2),
        (Path(s2_b["target_wav"]), "SPEAKER_02", s2_b["target_text"], "", 0.2),
    ]
    vocals3, bgm3, segs3, tsegs3 = _assemble_timeline_audio(
        tc03_clips, tmp_dir=tmp_dir / "tc03", bgm_path=tos_bgm, bgm_gain_db=-11.0
    )
    assert bgm3 is not None
    dur3 = len(vocals3) / SAMPLE_RATE
    v3_path = _write_wav_stereo_f32(tc03_gt / "vocals.wav", vocals3)
    _write_wav_stereo_f32(tc03_gt / "bgm.wav", bgm3)
    mix3_path = _write_wav_stereo_f32(tmp_dir / "tc03_mix.wav", vocals3 + bgm3)
    _mux_video_audio(tos_9x16, mix3_path, tc03_dir / "input.mp4", duration_sec=dur3)
    _write_gt_docs(
        tc03_gt,
        case_id="tc03_drama_dialogue_overlap",
        vocals_path=v3_path,
        duration_sec=dur3,
        segments=segs3,
        tsegments=tsegs3,
        write_rttm=True,
    )
    built["tc03_drama_dialogue_overlap"] = tc03_dir / "input.mp4"

    # --- tc05_drama_dynamic_hardsub (9:16 dynamic live-action + bold boxed yellow drama subs) ---
    tc05_dir = root / "cases" / "tc05_drama_dynamic_hardsub"
    tc05_gt = tc05_dir / "ground_truth"
    tc05_gt.mkdir(parents=True, exist_ok=True)
    used_fnames = {it.filename for it in females[:4]} | {it.filename for it in males[:4]}
    tc05_pool = [it for it in fleurs_items if it.filename not in used_fnames][:3]
    if len(tc05_pool) < 3:
        tc05_pool = fleurs_items[:3]
    tc05_clips = [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.3) for it in tc05_pool]
    vocals5, bgm5, segs5, tsegs5 = _assemble_timeline_audio(
        tc05_clips, tmp_dir=tmp_dir / "tc05", bgm_path=tos_bgm, bgm_gain_db=-12.0
    )
    assert bgm5 is not None
    dur5 = len(vocals5) / SAMPLE_RATE
    v5_path = _write_wav_stereo_f32(tc05_gt / "vocals.wav", vocals5)
    _write_wav_stereo_f32(tc05_gt / "bgm.wav", bgm5)
    mix5_path = _write_wav_stereo_f32(tmp_dir / "tc05_mix.wav", vocals5 + bgm5)
    _mux_video_audio(tos_9x16, mix5_path, tc05_gt / "clean_video.mp4", duration_sec=dur5)
    ass5_text, masks5 = _build_ass_and_masks(
        segs5, width=720, height=1280, fps=24.0, drama_style=True
    )
    ass5_path = tmp_dir / "tc05.ass"
    ass5_path.write_text(ass5_text, encoding="utf-8")
    _mux_video_audio(
        tos_9x16, mix5_path, tc05_dir / "input.mp4", duration_sec=dur5, ass_path=ass5_path
    )
    _write_gt_docs(
        tc05_gt,
        case_id="tc05_drama_dynamic_hardsub",
        vocals_path=v5_path,
        duration_sec=dur5,
        segments=segs5,
        tsegments=tsegs5,
    )
    mask_doc5 = SubtitleMaskDoc(
        provider="ground_truth",
        video_path=str(tc05_dir / "input.mp4"),
        width=720,
        height=1280,
        fps=24.0,
        events=masks5,
        elapsed_sec=0.0,
    )
    (tc05_gt / "subtitle_masks.json").write_text(
        mask_doc5.model_dump_json(indent=2), encoding="utf-8"
    )
    built["tc05_drama_dynamic_hardsub"] = tc05_dir / "input.mp4"

    return built
