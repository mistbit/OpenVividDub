"""Tiered L0/L1/L2 multi-scenario Chinese export benchmark builder (10 scenarios)."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from open_vivid_dub.bench.fetcher import (
    SAMPLE_RATE,
    TOS_VIDEO_URL,
    FleursItem,
    _assemble_timeline_audio,
    _build_ass_and_masks,
    _download_file,
    _hf_endpoint,
    _normalize_rms,
    _run_ffmpeg,
    _write_gt_docs,
    _write_wav_stereo_f32,
    build_batch1_benchmarks,
    fetch_fleurs_slice,
)
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    BBox,
    CaseSpec,
    CaseThresholds,
    Segment,
    SubtitleMaskDoc,
    SubtitleMaskEvent,
)

TierName = Literal["L0", "L1", "L2"]

# 3 visually distinct scenes from Blender Tears of Steel (CC-BY 3.0)
_TOS_SCENES = {
    "outdoor_tech": ("00:01:25", 45),
    "indoor_closeup": ("00:03:10", 45),
    "dark_action": ("00:06:05", 45),
}

# 2 distinct pure orchestral music clips from Tears of Steel end credits (zero dialogue)
_TOS_BGM_CLIPS = {
    "orchestral_dramatic": ("00:10:35", 45),
    "orchestral_bright": ("00:11:10", 40),
}


def fetch_seed_tts_eval_parallel(
    datasets_dir: Path,
    *,
    max_items: int = 80,
    max_workers: int = 6,
) -> Path:
    """Download `max_items` official Seed-TTS-Eval zh items in parallel (prompt + target wavs)."""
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

    # Guarantee 6 speakers with >= 4 utterances each (supports rich 4-speaker drama & longform),
    # then maximize unique speaker diversity up to `max_items`.
    selected: list[str] = []
    used_lines: set[str] = set()
    multi_count = 0
    for spk_lines in by_speaker.values():
        if len(spk_lines) >= 4 and multi_count < 6:
            for ln in spk_lines[:4]:
                selected.append(ln)
                used_lines.add(ln)
            multi_count += 1
    for spk_lines in by_speaker.values():
        if len(selected) >= max_items:
            break
        if spk_lines[0] not in used_lines:
            selected.append(spk_lines[0])
            used_lines.add(spk_lines[0])
    # Fill remainder if max_items > unique speaker count (e.g., L2 full 2,020)
    if len(selected) < max_items:
        for ln in lines:
            if len(selected) >= max_items:
                break
            if ln not in used_lines:
                selected.append(ln)
                used_lines.add(ln)
    selected = selected[:max_items]

    tasks: list[tuple[str, Path]] = []
    records: list[dict[str, str]] = []
    seen_dl: set[Path] = set()
    for ln in selected:
        utt_id, prompt_text, rel_prompt_wav, target_text = ln.split("|")[:4]
        prompt_dest = prompts_dir / Path(rel_prompt_wav).name
        target_dest = wavs_dir / f"{utt_id}.wav"
        if prompt_dest not in seen_dl:
            seen_dl.add(prompt_dest)
            tasks.append(
                (
                    f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/{rel_prompt_wav}",
                    prompt_dest,
                )
            )
        if target_dest not in seen_dl:
            seen_dl.add(target_dest)
            tasks.append(
                (
                    f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/wavs/{utt_id}.wav",
                    target_dest,
                )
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

    pending = [(u, p) for u, p in tasks if not (p.exists() and p.stat().st_size > 0)]
    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_download_file, u, p) for u, p in pending]
            for fut in as_completed(futs):
                fut.result()

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "seed-tts-eval-zh",
                "count": len(records),
                "unique_speakers": len({r["speaker_id"] for r in records}),
                "items": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def _run_ffmpeg_remote(args: list[str], *, desc: str, retries: int = 4) -> None:
    """Run FFmpeg against a remote HTTP URL with automatic TLS/EOF retry."""
    import time

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            _run_ffmpeg(
                [
                    "-reconnect",
                    "1",
                    "-reconnect_streamed",
                    "1",
                    "-reconnect_delay_max",
                    "5",
                    *args,
                ],
                desc=desc,
            )
            return
        except RuntimeError as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Remote FFmpeg failed after {retries} retries ({desc}): {last_err}")


def _fetch_multi_scenes_and_bgm(
    raw_dir: Path,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path]]:
    """Fetch 3 distinct live-action scenes (both 16:9 and 9:16) and 3 distinct pure BGM styles."""
    tos_dir = raw_dir / "tos"
    tos_dir.mkdir(parents=True, exist_ok=True)
    scenes_16x9: dict[str, Path] = {}
    scenes_9x16: dict[str, Path] = {}
    bgms: dict[str, Path] = {}

    for name, (start_ts, dur) in _TOS_SCENES.items():
        p16 = tos_dir / f"tos_{name}_16x9.mp4"
        p9 = tos_dir / f"tos_{name}_9x16.mp4"
        if not p16.exists() or p16.stat().st_size == 0:
            _run_ffmpeg_remote(
                [
                    "-ss",
                    start_ts,
                    "-i",
                    TOS_VIDEO_URL,
                    "-t",
                    str(dur),
                    "-an",
                    "-vf",
                    "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=24",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    str(p16),
                ],
                desc=f"extract ToS scene {name} 16:9",
            )
        if not p9.exists() or p9.stat().st_size == 0:
            _run_ffmpeg(
                [
                    "-i",
                    str(p16),
                    "-an",
                    "-vf",
                    "scale=-2:1280,crop=720:1280,fps=24",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    str(p9),
                ],
                desc=f"crop ToS scene {name} 9:16",
            )
        scenes_16x9[name] = p16
        scenes_9x16[name] = p9

    for name, (start_ts, dur) in _TOS_BGM_CLIPS.items():
        bp = tos_dir / f"bgm_{name}.wav"
        if not bp.exists() or bp.stat().st_size < 100_000:
            _run_ffmpeg_remote(
                [
                    "-ss",
                    start_ts,
                    "-i",
                    TOS_VIDEO_URL,
                    "-t",
                    str(dur),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "2",
                    str(bp),
                ],
                desc=f"extract BGM {name}",
            )
        bgms[name] = bp

    # Add a third synthetic rhythmic electronic-chord BGM track (percussive + bass + pad, 45s)
    # so vocal separation is tested beyond purely orchestral music!
    elec_p = tos_dir / "bgm_electronic_pulse.wav"
    if not elec_p.exists() or elec_p.stat().st_size == 0:
        t = np.linspace(0.0, 45.0, SAMPLE_RATE * 45, endpoint=False, dtype=np.float32)
        beat_env = np.exp(-((t % 0.5) * 14.0))
        kick = 0.45 * np.sin(2 * np.pi * (55.0 + 75.0 * np.exp(-((t % 0.5) * 28.0))) * t) * beat_env
        chord = (
            0.14 * np.sin(2 * np.pi * 220.0 * t)
            + 0.12 * np.sin(2 * np.pi * 261.63 * t)
            + 0.10 * np.sin(2 * np.pi * 329.63 * t)
            + 0.08 * np.sin(2 * np.pi * 440.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
        )
        rng = np.random.default_rng(7)
        hihat = (
            0.07
            * rng.standard_normal(len(t)).astype(np.float32)
            * np.exp(-(((t + 0.25) % 0.5) * 40.0))
        )
        mono = np.clip(kick + chord + hihat, -0.9, 0.9)
        stereo = np.stack([mono, np.roll(mono, 120)], axis=1)
        _write_wav_stereo_f32(elec_p, _normalize_rms(stereo, target_dbfs=-18.0))
    bgms["electronic_pulse"] = elec_p

    return scenes_16x9, scenes_9x16, bgms


def _fast_mux(
    video: Path,
    audio_wav: Path,
    output_mp4: Path,
    *,
    duration_sec: float,
    ass_path: Path | None = None,
) -> Path:
    """Fast deterministic mux with H.264 veryfast preset for tight <20ms A/V sync."""
    args = ["-stream_loop", "-1", "-i", str(video), "-i", str(audio_wav)]
    if ass_path is not None:
        escaped = str(ass_path.resolve()).replace("\\", "/").replace(":", r"\:")
        args.extend(["-vf", f"ass='{escaped}'"])
    args.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{duration_sec:.3f}",
            str(output_mp4),
        ]
    )
    _run_ffmpeg(args, desc=f"fast mux {output_mp4.name}")
    return output_mp4


def _write_case_yaml(case_dir: Path, spec: CaseSpec) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    data = spec.model_dump(mode="json")
    (case_dir / "case.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _speed_up_wav(src_wav: Path, dst_wav: Path, factor: float = 1.22) -> Path:
    """Pitch-preserving speedup using ffmpeg-full's `rubberband` (or `atempo` fallback)."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            resolve_ffmpeg(),
            "-y",
            "-v",
            "error",
            "-i",
            str(src_wav),
            "-af",
            f"rubberband=tempo={factor:.3f}",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            str(dst_wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        _run_ffmpeg(
            [
                "-i",
                str(src_wav),
                "-af",
                f"atempo={factor:.3f}",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                str(dst_wav),
            ],
            desc=f"atempo {src_wav.name}",
        )
    return dst_wav


def _apply_reverb_and_noise(
    vocals: np.ndarray,
    *,
    snr_db: float = 8.0,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Add realistic early-reflection room reverb + pink outdoor ambient noise."""
    # Simple early reflections (18ms, 37ms, 63ms taps)
    reverb = vocals.copy()
    for delay_ms, gain in ((18, 0.28), (37, 0.18), (63, 0.11)):
        shift = int(SAMPLE_RATE * delay_ms / 1000.0)
        if shift < len(vocals):
            reverb[shift:] += gain * vocals[:-shift]
    reverb = np.clip(reverb, -0.95, 0.95)

    # Generate 1/f pink-ish outdoor noise via FFT shaping
    rng = np.random.default_rng(seed)
    n = len(vocals)
    white = rng.standard_normal((n, 2)).astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    pink_filter = 1.0 / np.maximum(freqs, 40.0) ** 0.55
    pink = np.fft.irfft(np.fft.rfft(white, axis=0) * pink_filter[:, None], n=n, axis=0).astype(
        np.float32
    )
    v_rms = float(np.sqrt(np.mean(reverb**2) + 1e-12))
    p_rms = float(np.sqrt(np.mean(pink**2) + 1e-12))
    target_noise_rms = v_rms / (10.0 ** (snr_db / 20.0))
    noise = np.clip(pink * (target_noise_rms / p_rms), -0.8, 0.8)
    return reverb, noise


def _build_top_title_and_subs_ass(
    segments: list[Segment],
    *,
    width: int,
    height: int,
    fps: float,
    top_title: str,
    watermark_text: str | None = None,
) -> tuple[str, list[SubtitleMaskEvent]]:
    """Build short-drama ASS with simultaneous top title banner + bottom yellow subs."""
    base_ass, events = _build_ass_and_masks(
        segments,
        width=width,
        height=height,
        fps=fps,
        drama_style=True,
        watermark_text=watermark_text,
    )
    max_end = max((s.end_sec for s in segments), default=1.0)
    title_style = (
        "Style: TopTitle,Heiti SC,42,&H0030D5FF,&H000000FF,&H00000000,&H90000000,"
        "1,0,0,0,100,100,0,0,3,3,1,8,30,30,90,1"
    )
    base_ass = base_ass.replace("[Events]", f"{title_style}\n\n[Events]")
    from open_vivid_dub.bench.fetcher import _format_ass_time

    base_ass += f"Dialogue: 2,0:00:00.00,{_format_ass_time(max_end)},TopTitle,,0,0,0,,{top_title}\n"
    tw = min(width - 40, len(top_title) * 44 + 40)
    tx1 = max(0, (width - tw) // 2)
    events.insert(
        0,
        SubtitleMaskEvent(
            event_id="title_0001",
            start_sec=0.0,
            end_sec=round(max_end, 3),
            start_frame=0,
            end_frame=int(round(max_end * fps)),
            bbox=BBox(x1=tx1, y1=82, x2=min(width, tx1 + tw), y2=142),
            text=top_title,
            category="title",
            confidence=1.0,
        ),
    )
    return base_ass, events


def build_l1_dev_benchmarks(benchmarks_root: Path) -> dict[str, Path]:
    """Build L1 (`dev`) multi-scenario benchmark suite (~1h total audio/video, ~1.5GB).

    Covers Scenarios S01, S02, S03, S04, S06, S07, S08, S09, S10-longform + standalone pools:
      - `fleurs_zh_en_dev` (120 parallel zh-en sentences)
      - `seed_tts_eval_zh` (80 zero-shot cloning pairs, ~60+ speakers)
    """
    root = benchmarks_root.resolve()
    raw_dir = root / "raw"
    datasets_dir = root / "datasets"
    tmp_dir = raw_dir / "_tmp_l1"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # First keep L0 baseline cases intact
    built = build_batch1_benchmarks(root)

    # Expand standalone audio benchmark pools
    fleurs_items = fetch_fleurs_slice(raw_dir, max_items=120)
    fleurs_manifest = datasets_dir / "fleurs_zh_en_dev" / "manifest.json"
    fleurs_manifest.parent.mkdir(parents=True, exist_ok=True)
    fleurs_manifest.write_text(
        json.dumps(
            {
                "dataset": "google/fleurs (cmn_hans_cn <-> en_us dev)",
                "count": len(fleurs_items),
                "items": [
                    {
                        "sentence_id": it.sentence_id,
                        "wav_path": str(it.wav_path),
                        "zh_text": it.zh_text,
                        "en_text": it.en_text,
                        "gender": it.gender,
                    }
                    for it in fleurs_items
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    built["dataset:fleurs_zh_en_dev"] = fleurs_manifest

    seed_manifest = fetch_seed_tts_eval_parallel(datasets_dir, max_items=80)
    built["dataset:seed_tts_eval_zh"] = seed_manifest
    seed_items = json.loads(seed_manifest.read_text(encoding="utf-8"))["items"]

    scenes_16x9, scenes_9x16, bgms = _fetch_multi_scenes_and_bgm(raw_dir)

    # Helper to construct a case directory cleanly
    def _build_l1_case(
        spec: CaseSpec,
        clips: list[tuple[Path, str, str, str, float]],
        *,
        video_base: Path,
        width: int,
        height: int,
        bgm_path: Path | None = None,
        bgm_gain_db: float = -12.0,
        add_noise_snr_db: float | None = None,
        hardsub_mode: Literal["none", "knowledge", "drama", "drama_with_title"] = "none",
        watermark: str | None = None,
        top_title: str | None = None,
        write_rttm: bool = False,
    ) -> Path:
        cdir = root / "cases" / spec.id
        gt_dir = cdir / "ground_truth"
        gt_dir.mkdir(parents=True, exist_ok=True)
        _write_case_yaml(cdir, spec)
        existing_mp4 = cdir / "input.mp4"
        if (
            existing_mp4.exists()
            and existing_mp4.stat().st_size > 100_000
            and (gt_dir / "transcript.json").exists()
        ):
            return existing_mp4

        vocals, bgm, segs, tsegs = _assemble_timeline_audio(
            clips, tmp_dir=tmp_dir / spec.id, bgm_path=bgm_path, bgm_gain_db=bgm_gain_db
        )
        dur = len(vocals) / SAMPLE_RATE
        v_path = _write_wav_stereo_f32(gt_dir / "vocals.wav", vocals)

        if add_noise_snr_db is not None:
            reverb_v, noise = _apply_reverb_and_noise(vocals, snr_db=add_noise_snr_db)
            b_eff = noise if bgm is None else np.clip(bgm + noise, -0.95, 0.95)
            _write_wav_stereo_f32(gt_dir / "bgm.wav", b_eff)
            mix_wav = _write_wav_stereo_f32(tmp_dir / f"{spec.id}_mix.wav", reverb_v + b_eff)
        elif bgm is not None:
            _write_wav_stereo_f32(gt_dir / "bgm.wav", bgm)
            mix_wav = _write_wav_stereo_f32(tmp_dir / f"{spec.id}_mix.wav", vocals + bgm)
        else:
            mix_wav = v_path

        if hardsub_mode != "none":
            _fast_mux(video_base, mix_wav, gt_dir / "clean_video.mp4", duration_sec=dur)
            if hardsub_mode == "drama_with_title":
                ass_txt, masks = _build_top_title_and_subs_ass(
                    segs,
                    width=width,
                    height=height,
                    fps=24.0,
                    top_title=top_title or "第12集｜豪门反转高能现场",
                    watermark_text=watermark,
                )
            else:
                ass_txt, masks = _build_ass_and_masks(
                    segs,
                    width=width,
                    height=height,
                    fps=24.0,
                    drama_style=(hardsub_mode == "drama"),
                    watermark_text=watermark,
                )
            ass_p = tmp_dir / f"{spec.id}.ass"
            ass_p.write_text(ass_txt, encoding="utf-8")
            out_mp4 = _fast_mux(
                video_base, mix_wav, cdir / "input.mp4", duration_sec=dur, ass_path=ass_p
            )
            mask_doc = SubtitleMaskDoc(
                provider="ground_truth",
                video_path=str(out_mp4),
                width=width,
                height=height,
                fps=24.0,
                events=masks,
                elapsed_sec=0.0,
            )
            (gt_dir / "subtitle_masks.json").write_text(
                mask_doc.model_dump_json(indent=2), encoding="utf-8"
            )
        else:
            out_mp4 = _fast_mux(video_base, mix_wav, cdir / "input.mp4", duration_sec=dur)

        _write_gt_docs(
            gt_dir,
            case_id=spec.id,
            vocals_path=v_path,
            duration_sec=dur,
            segments=segs,
            tsegments=tsegs,
            write_rttm=write_rttm,
        )
        return out_mp4

    # L1 Case S01: Knowledge Standard Mandarin (25 FLEURS sentences, ~3.5-4 min)
    s01_items: list[FleursItem] = fleurs_items[12:37]
    built["l1_s01_knowledge_25seg"] = _build_l1_case(
        CaseSpec(
            id="l1_s01_knowledge_25seg",
            title="[L1-S01] Standard Chinese Knowledge Benchmark (25 FLEURS zh->en sentences)",
            category="knowledge",
            aspect_ratio="16:9",
            tier="A_public",
            source_datasets=["google/fleurs cmn_hans_cn+en_us (25 sentences)"],
            thresholds=CaseThresholds(asr_cer_max=0.03, translate_mqm_min=85.0),
        ),
        [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.35) for it in s01_items],
        video_base=scenes_16x9["indoor_closeup"],
        width=1280,
        height=720,
    )

    # L1 Case S03: Fast-Paced Knowledge Explainer (1.22x speed-tightened, 15 segments)
    fast_clips: list[tuple[Path, str, str, str, float]] = []
    for idx, it in enumerate(fleurs_items[37:52]):
        fast_w = _speed_up_wav(it.wav_path, tmp_dir / f"fast_{idx:02d}.wav", factor=1.22)
        fast_clips.append((fast_w, "SPEAKER_00", it.zh_text, it.en_text, 0.18))
    built["l1_s03_fast_paced_explainer"] = _build_l1_case(
        CaseSpec(
            id="l1_s03_fast_paced_explainer",
            title="[L1-S03] Fast-Paced High-Density Knowledge Speech (1.22x tempo stress test)",
            category="knowledge",
            aspect_ratio="16:9",
            tier="B_synthetic",
            source_datasets=["google/fleurs (15 fast-paced segments)"],
            has_bgm=True,
            thresholds=CaseThresholds(translate_max_cps_ratio=1.25),
        ),
        fast_clips,
        video_base=scenes_16x9["outdoor_tech"],
        width=1280,
        height=720,
        bgm_path=bgms["electronic_pulse"],
        bgm_gain_db=-14.0,
    )

    # L1 Case S04: 4-Speaker Short-Drama Dense Dialogue with Overlapping Interruptions
    grouped: dict[str, list[dict[str, str]]] = {}
    for rec in seed_items:
        grouped.setdefault(rec["speaker_id"], []).append(rec)
    ranked_spks = sorted(grouped.values(), key=len, reverse=True)
    four_spks = ranked_spks[:4]
    spk_turns: list[list[tuple[Path, str]]] = []
    for recs in four_spks:
        turns: list[tuple[Path, str]] = [
            (Path(recs[0]["prompt_wav"]), recs[0]["prompt_text"]),
        ]
        for r in recs[:3]:
            turns.append((Path(r["target_wav"]), r["target_text"]))
        spk_turns.append(turns)

    max_rounds = max(len(t) for t in spk_turns)
    s04_clips: list[tuple[Path, str, str, str, float]] = []
    for turn_i in range(max_rounds):
        for spk_i, turns in enumerate(spk_turns):
            if turn_i >= len(turns):
                continue
            wav_p, zh_txt = turns[turn_i]
            # Inject realistic overlapping interruptions (-0.45s) on rapid back-and-forth
            gap = -0.45 if ((turn_i + spk_i) % 3 == 1 and len(s04_clips) > 0) else 0.18
            s04_clips.append((wav_p, f"SPEAKER_0{spk_i}", zh_txt, "", gap))
    built["l1_s04_drama_4spk_overlap"] = _build_l1_case(
        CaseSpec(
            id="l1_s04_drama_4spk_overlap",
            title="[L1-S04] Short-Drama 4-Speaker Dense Dialogue with Overlaps (9:16)",
            category="drama",
            aspect_ratio="9:16",
            tier="B_synthetic",
            source_datasets=[
                "seed-tts-eval-zh (4 verified speakers x 4 turns)",
                "ToS orchestral BGM",
            ],
            has_bgm=True,
            expected_speakers=4,
            thresholds=CaseThresholds(diarization_der_max=0.12, separate_sisdr_min_db=12.0),
        ),
        s04_clips,
        video_base=scenes_9x16["indoor_closeup"],
        width=720,
        height=1280,
        bgm_path=bgms["orchestral_dramatic"],
        bgm_gain_db=-10.0,
        write_rttm=True,
    )

    # L1 Case S06: Heavy Electronic BGM Separation Torture Test (-6 dB loud BGM!)
    built["l1_s06_heavy_electronic_bgm"] = _build_l1_case(
        CaseSpec(
            id="l1_s06_heavy_electronic_bgm",
            title="[L1-S06] Heavy Rhythmic Electronic BGM Separation (-6 dB SNR torture test)",
            category="drama",
            aspect_ratio="9:16",
            tier="B_synthetic",
            source_datasets=["google/fleurs (12 segments)", "electronic_pulse BGM @ -6dB"],
            has_bgm=True,
            thresholds=CaseThresholds(separate_sisdr_min_db=10.5),
        ),
        [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.3) for it in fleurs_items[52:64]],
        video_base=scenes_9x16["dark_action"],
        width=720,
        height=1280,
        bgm_path=bgms["electronic_pulse"],
        bgm_gain_db=-6.0,
    )

    # L1 Case S07: Noisy Outdoor + Room Reverb Far-Field Speech (+8 dB SNR)
    built["l1_s07_noisy_reverb_speech"] = _build_l1_case(
        CaseSpec(
            id="l1_s07_noisy_reverb_speech",
            title="[L1-S07] Noisy Outdoor + Reverberant Mandarin Speech (+8 dB SNR)",
            category="mixed",
            aspect_ratio="9:16",
            tier="B_synthetic",
            source_datasets=["google/fleurs (15 segments) + synthetic room reverb & pink noise"],
            has_bgm=True,
            thresholds=CaseThresholds(asr_cer_max=0.08, separate_sisdr_min_db=9.0),
        ),
        [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.3) for it in fleurs_items[64:79]],
        video_base=scenes_9x16["outdoor_tech"],
        width=720,
        height=1280,
        add_noise_snr_db=8.0,
    )

    # L1 Case S08: Multi-Scene Knowledge Hardsub + Corner Watermark (bright indoor close-up face!)
    built["l1_s08_hardsub_face_logo"] = _build_l1_case(
        CaseSpec(
            id="l1_s08_hardsub_face_logo",
            title="[L1-S08] Close-up Human Background Hardsub + Watermark Non-Erasure Check",
            category="knowledge",
            aspect_ratio="16:9",
            tier="B_synthetic",
            source_datasets=["ToS indoor_closeup 16:9", "google/fleurs (10 segments)"],
            has_bgm=True,
            has_hardsub=True,
            has_watermark_distractor=True,
            thresholds=CaseThresholds(erase_false_positive_max=0.03),
        ),
        [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.35) for it in fleurs_items[79:89]],
        video_base=scenes_16x9["indoor_closeup"],
        width=1280,
        height=720,
        bgm_path=bgms["orchestral_bright"],
        bgm_gain_db=-13.0,
        hardsub_mode="knowledge",
        watermark="硬核知识频道",
    )

    # L1 Case S09: Short-Drama Top-Title Banner + Bottom Bold Yellow Subs (Dark Action 9:16)
    built["l1_s09_drama_title_and_subs"] = _build_l1_case(
        CaseSpec(
            id="l1_s09_drama_title_and_subs",
            title="[L1-S09] Short-Drama Top Title Banner + Bottom Hardsub Discrimination (9:16)",
            category="drama",
            aspect_ratio="9:16",
            tier="B_synthetic",
            source_datasets=["ToS dark_action 9:16", "google/fleurs (10 segments)"],
            has_bgm=True,
            has_hardsub=True,
            has_watermark_distractor=True,
            thresholds=CaseThresholds(erase_false_positive_max=0.05),
        ),
        [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.25) for it in fleurs_items[89:99]],
        video_base=scenes_9x16["dark_action"],
        width=720,
        height=1280,
        bgm_path=bgms["orchestral_dramatic"],
        bgm_gain_db=-11.0,
        hardsub_mode="drama_with_title",
        top_title="第12集｜终极反转高能现场",
        watermark="爆款短剧",
    )

    # L1 Case S10: 5-Minute Continuous Long-Form Stability Stress Test (~300s, 30+ segments)
    long_items = fleurs_items[90:120] if len(fleurs_items) >= 120 else fleurs_items[:30]
    built["l1_s10_longform_5min"] = _build_l1_case(
        CaseSpec(
            id="l1_s10_longform_5min",
            title="[L1-S10] 5-Minute Continuous Long-Form Timing & Memory Stability Stress Test",
            category="knowledge",
            aspect_ratio="16:9",
            tier="B_synthetic",
            source_datasets=["google/fleurs (30 continuous segments)", "ToS orchestral BGM"],
            has_bgm=True,
            has_hardsub=True,
            has_watermark_distractor=True,
            thresholds=CaseThresholds(ingest_av_drift_max_ms=50.0, asr_cer_max=0.04),
        ),
        [(it.wav_path, "SPEAKER_00", it.zh_text, it.en_text, 0.35) for it in long_items],
        video_base=scenes_16x9["outdoor_tech"],
        width=1280,
        height=720,
        bgm_path=bgms["orchestral_bright"],
        bgm_gain_db=-14.0,
        hardsub_mode="knowledge",
        watermark="OpenVividDub 长片压测",
    )

    return built


def fetch_tier(benchmarks_root: Path, *, tier: TierName = "L1") -> dict[str, Path]:
    """Dispatch `L0`, `L1`, or `L2` benchmark dataset preparation."""
    if tier == "L0":
        return build_batch1_benchmarks(benchmarks_root)
    if tier == "L1":
        return build_l1_dev_benchmarks(benchmarks_root)

    # L2 (`full`): expands L1 + full FLEURS dev (409 items) + full Seed-TTS-Eval zh (2,020 items)
    built = build_l1_dev_benchmarks(benchmarks_root)
    raw_dir = benchmarks_root.resolve() / "raw"
    datasets_dir = benchmarks_root.resolve() / "datasets"
    fleurs_all = fetch_fleurs_slice(raw_dir, max_items=409)
    fleurs_manifest = datasets_dir / "fleurs_zh_en_dev" / "manifest.json"
    fleurs_manifest.write_text(
        json.dumps(
            {
                "dataset": "google/fleurs (full cmn_hans_cn <-> en_us dev)",
                "count": len(fleurs_all),
                "items": [
                    {
                        "sentence_id": it.sentence_id,
                        "wav_path": str(it.wav_path),
                        "zh_text": it.zh_text,
                        "en_text": it.en_text,
                        "gender": it.gender,
                    }
                    for it in fleurs_all
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    built["dataset:fleurs_zh_en_full_dev"] = fleurs_manifest
    built["dataset:seed_tts_eval_zh_full"] = fetch_seed_tts_eval_parallel(
        datasets_dir, max_items=2020, max_workers=8
    )
    return built
