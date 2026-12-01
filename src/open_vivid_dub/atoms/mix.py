"""Atom 06 (`mix`): Pause-borrowing alignment, rubberband time-stretch, BGM ducking & EBU R128."""

from __future__ import annotations

import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

from open_vivid_dub.evals.mix_eval import evaluate_mix
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    AlignedDoc,
    AlignedSegment,
    AtomEvalResult,
    DubManifest,
    DubSegment,
    MixResult,
    TranslatedDoc,
)

MIX_SAMPLE_RATE = 48000


@dataclass(slots=True)
class PlannedPlacement:
    """Computed non-overlapping placement & speed ratio for a single dubbed segment."""

    dub_seg: DubSegment
    source_text: str
    start_sec: float
    end_sec: float
    applied_speed_ratio: float


def _read_wav_stereo_f64(path: Path, *, target_sr: int = MIX_SAMPLE_RATE) -> np.ndarray:
    """Read PCM WAV into `(n_samples, 2)` float64 stereo resampled to `target_sr`."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros((0, 2), dtype=np.float64)
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {path}")

    if ch == 1:
        stereo = np.stack([arr, arr], axis=1)
    else:
        stereo = arr.reshape(-1, ch)[:, :2].copy()

    if sr != target_sr and stereo.shape[0] > 0:
        g = gcd(int(sr), int(target_sr))
        up, down = int(target_sr) // g, int(sr) // g
        left = resample_poly(stereo[:, 0], up, down)
        right = resample_poly(stereo[:, 1], up, down)
        stereo = np.stack([left, right], axis=1).astype(np.float64)
    return np.ascontiguousarray(stereo, dtype=np.float64)


def _write_wav_stereo_pcm16(
    path: Path, stereo: np.ndarray, *, sample_rate: int = MIX_SAMPLE_RATE
) -> float:
    """Write `(n_samples, 2)` float64 stereo audio to 16-bit PCM WAV and return duration_sec."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return float(pcm16.shape[0] / max(1, sample_rate))


def _wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return float(wf.getnframes() / max(1, wf.getframerate()))


def plan_aligned_timeline(
    manifest: DubManifest,
    *,
    translated: TranslatedDoc | None = None,
    total_duration_sec: float | None = None,
    min_gap_sec: float = 0.04,
    soft_max_speed_ratio: float = 1.20,
    hard_max_speed_ratio: float = 1.65,
    max_lead_borrow_sec: float = 0.60,
    max_tail_borrow_sec: float = 0.90,
) -> tuple[list[PlannedPlacement], float]:
    """Plan non-overlapping segment placements using pause borrowing before time-stretching.

    Strategy:
    1. Never slow down audio (`applied_speed_ratio >= 1.0`) — slow windows stay natural.
    2. When `actual_duration_sec > target_duration_sec`, borrow silent gaps before/after
       (including slack inside an adjacent under-filled segment) up to safe sync bounds.
    3. Only apply pitch-preserving time-stretch when the borrowed window is still shorter
       than `actual_duration_sec`, guaranteeing `overlap_count == 0`.
    """
    src_by_id = {s.segment_id: s.source_text for s in (translated.segments if translated else [])}
    segs = sorted(manifest.segments, key=lambda s: (s.target_start_sec, s.target_end_sec))
    if not segs:
        return [], float(total_duration_sec or 0.0)

    natural_end = max(s.target_end_sec for s in segs)
    canvas_dur = max(float(total_duration_sec or 0.0), natural_end)

    # Precompute how much each segment's start can safely be delayed without hurting itself
    # (when actual_duration_sec < target_duration_sec, it has internal slack!).
    n = len(segs)
    internal_slack: list[float] = []
    for s in segs:
        tgt_dur = max(0.15, s.target_end_sec - s.target_start_sec)
        slack = max(0.0, tgt_dur - s.actual_duration_sec)
        internal_slack.append(slack)

    placements: list[PlannedPlacement] = []
    prev_end = 0.0

    for i, s in enumerate(segs):
        actual_dur = max(0.05, float(s.actual_duration_sec))
        tgt_start = max(0.0, float(s.target_start_sec))
        tgt_end = max(tgt_start + 0.15, float(s.target_end_sec))

        earliest_allowed = 0.0 if i == 0 else (prev_end + min_gap_sec)
        start_i = max(tgt_start, earliest_allowed)

        # Compute hard upper bound before next segment (allowing bounded borrow into next slack)
        if i < n - 1:
            nxt = segs[i + 1]
            # Allow pushing next segment slightly later ONLY up to its own internal slack
            # or a small bounded ripple (0.35s) if next has slack after it.
            next_slack_shift = min(max_tail_borrow_sec, internal_slack[i + 1] * 0.85)
            # Also look at gap between tgt_end and nxt.target_start_sec
            next_ceiling = max(
                start_i + 0.15,
                nxt.target_start_sec + next_slack_shift - min_gap_sec,
            )
            max_end_i = min(canvas_dur, max(tgt_end, tgt_end + max_tail_borrow_sec), next_ceiling)
            # Keep max_end_i above start_i + 0.15 if consecutive GT segments overlapped
            if max_end_i < start_i + 0.15:
                # If source segments overlapped in GT, grant fair share of combined window
                max_end_i = min(canvas_dur, max(start_i + 0.25, nxt.target_end_sec - 0.25))
        else:
            max_end_i = min(canvas_dur, max(tgt_end, tgt_end + max_tail_borrow_sec))

        # Step A: Prefer keeping exact onset `start_i` and borrowing tail silence first;
        # only pull `start_i` earlier if the tail-borrowed window is still too short.
        avail_from_start = max(0.15, max_end_i - start_i)
        if actual_dur > avail_from_start and start_i > earliest_allowed:
            gap_before = start_i - earliest_allowed
            needed_extra = actual_dur - avail_from_start
            lead_pull = min(gap_before, max_lead_borrow_sec, needed_extra)
            start_i -= lead_pull
            avail_from_start = max(0.15, max_end_i - start_i)

        # Step B: Decide final speed ratio and end_sec
        if actual_dur <= avail_from_start:
            # Fits cleanly at natural 1.0x speed inside available borrowed window!
            speed_ratio = 1.0
            end_i = start_i + actual_dur
        else:
            needed_ratio = actual_dur / avail_from_start
            # If we can hit <= soft_max_speed_ratio by slightly borrowing up to canvas_dur
            # for the final segment, prefer gentle stretch
            speed_ratio = min(hard_max_speed_ratio, max(1.0, needed_ratio))
            stretched_dur = actual_dur / speed_ratio
            end_i = min(max_end_i, start_i + stretched_dur)
            # Recompute true effective ratio if clamped by max_end_i
            final_slot = max(0.15, end_i - start_i)
            if actual_dur / final_slot > speed_ratio:
                speed_ratio = actual_dur / final_slot

        # Never trigger rubberband for <1.5% micro-adjustment if it still fits without overlap
        if 1.0 < speed_ratio <= 1.015 and (start_i + actual_dur) <= max_end_i:
            speed_ratio = 1.0
            end_i = start_i + actual_dur

        placements.append(
            PlannedPlacement(
                dub_seg=s,
                source_text=src_by_id.get(s.segment_id, ""),
                start_sec=round(start_i, 4),
                end_sec=round(end_i, 4),
                applied_speed_ratio=round(speed_ratio, 4),
            )
        )
        prev_end = end_i

    # Guarantee canvas covers final segment
    final_canvas = max(canvas_dur, prev_end + 0.05)
    return placements, round(final_canvas, 4)


def time_stretch_audio(
    input_wav: Path,
    speed_ratio: float,
    *,
    target_sr: int = MIX_SAMPLE_RATE,
    use_rubberband: bool = True,
) -> np.ndarray:
    """Pitch-preserving time-stretch via FFmpeg `rubberband` (or `atempo` fallback)."""
    if abs(speed_ratio - 1.0) <= 0.01:
        return _read_wav_stereo_f64(input_wav, target_sr=target_sr)

    ffmpeg = resolve_ffmpeg()
    if use_rubberband:
        af = (
            f"rubberband=tempo={speed_ratio:.5f}:pitch=1.0:"
            "formant=preserved:transients=crisp:detector=compound"
        )
    else:
        af = f"atempo={min(2.0, max(0.5, speed_ratio)):.5f}"

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_wav),
            "-af",
            af,
            "-ar",
            str(target_sr),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 and use_rubberband:
            # Transparent fallback to atempo if rubberband filter fails on an edge clip
            return time_stretch_audio(
                input_wav, speed_ratio, target_sr=target_sr, use_rubberband=False
            )
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg time-stretch failed: {proc.stderr.strip()}")
        return _read_wav_stereo_f64(tmp_path, target_sr=target_sr)
    finally:
        tmp_path.unlink(missing_ok=True)


def compute_ducking_gain(
    vocal_bus: np.ndarray,
    *,
    sample_rate: int = MIX_SAMPLE_RATE,
    duck_db: float = -8.0,
    speech_thresh_db: float = -36.0,
    attack_ms: float = 120.0,
    release_ms: float = 380.0,
) -> np.ndarray:
    """Compute smooth lookahead BGM ducking gain curve in linear amplitude `[duck_lin, 1.0]`."""
    n = vocal_bus.shape[0]
    if n == 0:
        return np.ones(0, dtype=np.float64)

    # Downsample envelope to 100 Hz (10ms frames) for ultra-fast smooth filtering
    hop = max(1, int(sample_rate * 0.010))
    n_frames = max(1, (n + hop - 1) // hop)
    padded_len = n_frames * hop
    mono = np.mean(np.abs(vocal_bus), axis=1)
    if padded_len > n:
        mono = np.pad(mono, (0, padded_len - n))
    frame_rms = np.sqrt(np.mean(mono.reshape(n_frames, hop) ** 2, axis=1) + 1e-12)

    thresh_lin = float(10.0 ** (speech_thresh_db / 20.0))
    active = (frame_rms >= thresh_lin).astype(np.float64)

    # Hold speech gate open slightly before (lookahead) and after (release tail) speech
    hold_frames = max(1, int(round((attack_ms + release_ms) / 20.0)))
    held = maximum_filter1d(active, size=hold_frames, mode="constant", cval=0.0)
    smooth_frames = max(3, int(round(release_ms / 15.0)))
    smoothed = uniform_filter1d(held, size=smooth_frames, mode="nearest")

    duck_lin = float(10.0 ** (duck_db / 20.0))
    gain_frames = 1.0 - smoothed * (1.0 - duck_lin)

    # Linearly upsample frame gains back to full 48kHz sample resolution
    x_frames = np.linspace(0.0, float(n - 1), n_frames)
    x_samples = np.arange(n, dtype=np.float64)
    return np.interp(x_samples, x_frames, gain_frames)


def _soft_brickwall_limit(stereo: np.ndarray, *, ceiling_db: float = -1.2) -> np.ndarray:
    """Apply smooth lookahead peak limiting strictly enforcing `peak <= ceiling_db`."""
    ceiling = float(10.0 ** (ceiling_db / 20.0))
    abs_peak = np.max(np.abs(stereo), axis=1)
    if float(np.max(abs_peak)) <= ceiling:
        return stereo

    # Smooth 5ms peak envelope so gain reduction sounds transparent (no harsh clipping!)
    win = max(1, int(MIX_SAMPLE_RATE * 0.005))
    env = maximum_filter1d(abs_peak, size=win, mode="nearest")
    env_smooth = uniform_filter1d(env, size=max(1, win // 2), mode="nearest")
    gain = np.where(env_smooth > ceiling, ceiling / np.maximum(env_smooth, 1e-12), 1.0)
    limited = stereo * gain[:, None]
    # Hard safety guard for any single-sample transient overshoot
    return np.clip(limited, -ceiling, ceiling)


def master_loudness_r128(
    stereo: np.ndarray,
    *,
    sample_rate: int = MIX_SAMPLE_RATE,
    target_lufs: float = -14.0,
    ceiling_db: float = -1.2,
) -> tuple[np.ndarray, float, float]:
    """Normalize integrated loudness to EBU R128 `target_lufs` with safe true-peak ceiling."""
    if stereo.shape[0] < int(sample_rate * 0.45):
        out = _soft_brickwall_limit(stereo.astype(np.float64, copy=True), ceiling_db=ceiling_db)
        peak = round(float(20.0 * np.log10(float(np.max(np.abs(out))) + 1e-12)), 2)
        return out, -70.0, peak

    meter = pyln.Meter(sample_rate)
    out = stereo.astype(np.float64, copy=True)

    # Iterative LUFS convergence (2 passes handles limiter gain reduction cleanly)
    for _ in range(2):
        cur_lufs = float(meter.integrated_loudness(out))
        if not np.isfinite(cur_lufs) or cur_lufs < -65.0:
            break
        diff_db = target_lufs - cur_lufs
        if abs(diff_db) <= 0.15:
            break
        # Cap boost to +24 dB to avoid amplifying pure silence
        gain_lin = float(10.0 ** (np.clip(diff_db, -24.0, 24.0) / 20.0))
        out = _soft_brickwall_limit(out * gain_lin, ceiling_db=ceiling_db)

    out = _soft_brickwall_limit(out, ceiling_db=ceiling_db)
    final_lufs = round(float(meter.integrated_loudness(out)), 2)
    final_peak = round(float(20.0 * np.log10(float(np.max(np.abs(out))) + 1e-12)), 2)
    return out, final_lufs, final_peak


def mix(
    manifest: DubManifest | Path,
    output_dir: Path,
    *,
    bgm_path: Path | None = None,
    translated: TranslatedDoc | Path | None = None,
    total_duration_sec: float | None = None,
    target_lufs: float = -14.0,
    max_true_peak_dbtp: float = -1.0,
    bgm_duck_db: float = -8.0,
    bgm_base_gain_db: float = -2.0,
    soft_max_speed_ratio: float = 1.20,
    use_rubberband: bool = True,
) -> MixResult:
    """Atom 06: Align dubbed segments, stretch via rubberband, duck BGM, and master to -14 LUFS."""
    t0 = time.perf_counter()
    dub_doc = (
        DubManifest.model_validate_json(manifest.read_text(encoding="utf-8"))
        if isinstance(manifest, Path)
        else manifest
    )
    tr_doc: TranslatedDoc | None = None
    if isinstance(translated, Path) and translated.exists():
        tr_doc = TranslatedDoc.model_validate_json(translated.read_text(encoding="utf-8"))
    elif isinstance(translated, TranslatedDoc):
        tr_doc = translated

    bgm_dur: float | None = None
    if bgm_path is not None and bgm_path.exists() and bgm_path.stat().st_size > 0:
        bgm_dur = _wav_duration_sec(bgm_path)

    eff_total_dur = total_duration_sec or bgm_dur
    placements, canvas_dur = plan_aligned_timeline(
        dub_doc,
        translated=tr_doc,
        total_duration_sec=eff_total_dur,
        soft_max_speed_ratio=soft_max_speed_ratio,
    )

    n_total = max(1, int(round(canvas_dur * MIX_SAMPLE_RATE)))
    vocal_bus = np.zeros((n_total, 2), dtype=np.float64)
    fade_samples = int(MIX_SAMPLE_RATE * 0.008)

    aligned_segs: list[AlignedSegment] = []
    for pl in placements:
        seg_wav = Path(pl.dub_seg.audio_path)
        if not seg_wav.exists():
            continue
        clip = time_stretch_audio(
            seg_wav,
            pl.applied_speed_ratio,
            target_sr=MIX_SAMPLE_RATE,
            use_rubberband=use_rubberband,
        )
        if clip.shape[0] == 0:
            continue

        # Clamp rendered clip cleanly to allocated [start_sec, end_sec] so zero overlap occurs
        slot_samples = max(1, int(round((pl.end_sec - pl.start_sec) * MIX_SAMPLE_RATE)))
        if clip.shape[0] > slot_samples:
            clip = clip[:slot_samples].copy()

        # Apply subtle 8ms edge fades
        f = min(fade_samples, clip.shape[0] // 4)
        if f > 1:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float64)[:, None]
            clip[:f] *= ramp
            clip[-f:] *= ramp[::-1]

        start_idx = max(0, min(n_total - 1, int(round(pl.start_sec * MIX_SAMPLE_RATE))))
        end_idx = min(n_total, start_idx + clip.shape[0])
        actual_len = end_idx - start_idx
        vocal_bus[start_idx:end_idx] += clip[:actual_len]

        actual_end_sec = round(start_idx / MIX_SAMPLE_RATE + actual_len / MIX_SAMPLE_RATE, 4)
        aligned_segs.append(
            AlignedSegment(
                segment_id=pl.dub_seg.segment_id,
                speaker_id=pl.dub_seg.speaker_id,
                start_sec=pl.start_sec,
                end_sec=max(pl.start_sec + 0.01, actual_end_sec),
                source_text=pl.source_text,
                translated_text=pl.dub_seg.text,
                applied_speed_ratio=pl.applied_speed_ratio,
            )
        )

    # Pre-normalize vocal bus to ~-15 LUFS so BGM balance stays consistent before ducking
    meter = pyln.Meter(MIX_SAMPLE_RATE)
    v_lufs = float(meter.integrated_loudness(vocal_bus))
    if np.isfinite(v_lufs) and v_lufs > -60.0:
        v_gain = float(10.0 ** (np.clip(-15.0 - v_lufs, -18.0, 18.0) / 20.0))
        vocal_bus *= v_gain

    mixed = vocal_bus.copy()
    if bgm_path is not None and bgm_path.exists() and bgm_path.stat().st_size > 0:
        bgm = _read_wav_stereo_f64(bgm_path, target_sr=MIX_SAMPLE_RATE)
        if bgm.shape[0] < n_total:
            bgm = np.pad(bgm, ((0, n_total - bgm.shape[0]), (0, 0)))
        elif bgm.shape[0] > n_total:
            bgm = bgm[:n_total]

        bgm_rms = float(np.sqrt(np.mean(bgm**2) + 1e-12))
        if bgm_rms > 1e-5:
            # Keep BGM cleanly sitting underneath dialogue, then apply smooth speech ducking
            bgm_lufs = float(meter.integrated_loudness(bgm))
            if np.isfinite(bgm_lufs) and bgm_lufs > -60.0:
                target_bgm_lufs = -23.0 + bgm_base_gain_db
                bgm_gain = float(10.0 ** (np.clip(target_bgm_lufs - bgm_lufs, -24.0, 12.0) / 20.0))
                bgm *= bgm_gain
            duck_curve = compute_ducking_gain(
                vocal_bus, sample_rate=MIX_SAMPLE_RATE, duck_db=bgm_duck_db
            )
            mixed = vocal_bus + bgm * duck_curve[:, None]

    ceiling_db = min(-1.15, max_true_peak_dbtp - 0.15)
    mastered, final_lufs, final_peak = master_loudness_r128(
        mixed,
        sample_rate=MIX_SAMPLE_RATE,
        target_lufs=target_lufs,
        ceiling_db=ceiling_db,
    )

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    audio_out = out / "dubbed_audio_48k.wav"
    actual_dur = _write_wav_stereo_pcm16(audio_out, mastered, sample_rate=MIX_SAMPLE_RATE)

    aligned_doc = AlignedDoc(
        source_lang=tr_doc.source_lang if tr_doc is not None else "zh",
        target_lang=dub_doc.target_lang,
        segments=aligned_segs,
    )
    aligned_path = out / f"aligned_{dub_doc.target_lang}.json"
    aligned_path.write_text(aligned_doc.model_dump_json(indent=2), encoding="utf-8")

    sorted_aligned = sorted(aligned_segs, key=lambda s: s.start_sec)
    overlap_cnt = sum(
        1
        for i in range(1, len(sorted_aligned))
        if sorted_aligned[i].start_sec < sorted_aligned[i - 1].end_sec - 0.02
    )
    max_spd = max((s.applied_speed_ratio for s in aligned_segs), default=1.0)
    over_cnt = sum(1 for s in aligned_segs if s.applied_speed_ratio > soft_max_speed_ratio + 0.05)

    result = MixResult(
        dubbed_audio_path=str(audio_out),
        aligned_doc_path=str(aligned_path),
        duration_sec=round(actual_dur, 4),
        integrated_lufs=final_lufs if np.isfinite(final_lufs) else None,
        true_peak_dbtp=final_peak if np.isfinite(final_peak) else None,
        max_speed_ratio=round(max_spd, 4),
        segments_over_speed_limit=over_cnt,
        overlap_count=overlap_cnt,
        elapsed_sec=round(time.perf_counter() - t0, 3),
    )
    (out / "mix_result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


def verify_mix(
    result: MixResult | Path,
    *,
    case_id: str = "ad_hoc",
    target_lufs: float = -14.0,
    lufs_tolerance: float = 1.5,
    max_true_peak_dbtp: float = -1.0,
    max_speed_ratio: float = 1.25,
) -> AtomEvalResult:
    """Verify Atom 06 EBU R128 loudness, peak ceiling, overlap count, and speed ratio limits."""
    doc = (
        MixResult.model_validate_json(result.read_text(encoding="utf-8"))
        if isinstance(result, Path)
        else result
    )
    return evaluate_mix(
        doc,
        case_id=case_id,
        target_lufs=target_lufs,
        lufs_tolerance=lufs_tolerance,
        max_true_peak_dbtp=max_true_peak_dbtp,
        max_speed_ratio=max_speed_ratio,
    )
