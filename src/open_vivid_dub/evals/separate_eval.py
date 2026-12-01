"""Atom 02 (`separate`) evaluator: Ground-truth SI-SDR/SDR & reference-free BGM vocal leak."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    MetricItem,
    SeparateResult,
)


def _load_mono_f32(audio_path: Path, target_sr: int = 16000) -> np.ndarray:
    """Decode any audio/WAV to 1D float32 mono at `target_sr`."""
    if audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getframerate() == target_sr and wf.getsampwidth() == 2:
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if wf.getnchannels() > 1:
                    arr = arr.reshape(-1, wf.getnchannels()).mean(axis=1)
                return arr

    proc = subprocess.run(
        [
            resolve_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(target_sr),
            "-ac",
            "1",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Audio decode failed for {audio_path}: {proc.stderr.decode()[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _align_signals(
    estimate: np.ndarray,
    reference: np.ndarray,
    *,
    max_lag_samples: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    """Align lengths and optionally compensate tiny filter group delay (<= 20ms at 16kHz)."""
    n = min(len(estimate), len(reference))
    if n == 0:
        return estimate[:0], reference[:0]
    est = estimate[:n].astype(np.float64)
    ref = reference[:n].astype(np.float64)
    est = est - np.mean(est)
    ref = ref - np.mean(ref)

    if max_lag_samples > 0 and n > max_lag_samples * 4:
        # Check cross-correlation on a center window up to 10s for speed
        win = min(n, 160000)
        start = (n - win) // 2
        e_sub = est[start : start + win]
        r_sub = ref[start : start + win]
        best_lag = 0
        best_corr = -1e18
        # Coarse-to-fine search avoids O(N^2)
        for lag in range(-max_lag_samples, max_lag_samples + 1, 8):
            if lag >= 0:
                c = float(np.dot(e_sub[lag:], r_sub[: win - lag]))
            else:
                c = float(np.dot(e_sub[: win + lag], r_sub[-lag:]))
            if c > best_corr:
                best_corr = c
                best_lag = lag
        for lag in range(
            max(-max_lag_samples, best_lag - 8), min(max_lag_samples, best_lag + 8) + 1
        ):
            if lag >= 0:
                c = float(np.dot(e_sub[lag:], r_sub[: win - lag]))
            else:
                c = float(np.dot(e_sub[: win + lag], r_sub[-lag:]))
            if c > best_corr:
                best_corr = c
                best_lag = lag
        if best_lag > 0:
            est = est[best_lag:]
            ref = ref[: len(est)]
        elif best_lag < 0:
            ref = ref[-best_lag:]
            est = est[: len(ref)]
    return est, ref


def compute_si_sdr_db(
    estimate: np.ndarray,
    reference: np.ndarray,
    *,
    align_lag: bool = True,
    eps: float = 1e-10,
) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    est, ref = _align_signals(estimate, reference, max_lag_samples=320 if align_lag else 0)
    if len(ref) == 0:
        return -100.0
    ref_energy = float(np.dot(ref, ref)) + eps
    alpha = float(np.dot(est, ref)) / ref_energy
    s_target = alpha * ref
    e_noise = est - s_target
    target_pow = float(np.dot(s_target, s_target)) + eps
    noise_pow = float(np.dot(e_noise, e_noise)) + eps
    return float(10.0 * np.log10(target_pow / noise_pow))


def compute_sdr_db(
    estimate: np.ndarray,
    reference: np.ndarray,
    *,
    eps: float = 1e-10,
) -> float:
    """Compute direct Signal-to-Distortion Ratio (SDR) in dB."""
    est, ref = _align_signals(estimate, reference, max_lag_samples=0)
    if len(ref) == 0:
        return -100.0
    ref_pow = float(np.dot(ref, ref)) + eps
    err = est - ref
    err_pow = float(np.dot(err, err)) + eps
    return float(10.0 * np.log10(ref_pow / err_pow))


def estimate_vocal_band_leak_ratio(bgm_mono: np.ndarray, sample_rate: int = 16000) -> float:
    """Reference-free proxy: fraction of 30ms frames with speech-band spectral dominance."""
    frame_len = int(sample_rate * 0.03)
    if len(bgm_mono) < frame_len:
        return 0.0
    n_frames = len(bgm_mono) // frame_len
    frames = bgm_mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    active = rms > 0.015
    if not np.any(active):
        return 0.0

    # FFT energy ratio in core speech formants (300Hz - 3400Hz) vs full spectrum
    spec = np.abs(np.fft.rfft(frames[active], axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sample_rate)
    speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    speech_ratio = spec[:, speech_mask].sum(axis=1) / (spec.sum(axis=1) + 1e-12)
    # Count frames strongly concentrated in speech band with high temporal modulation
    suspect = np.sum(speech_ratio > 0.88)
    return float(suspect / n_frames)


def evaluate_separate(
    result: SeparateResult,
    *,
    case_id: str = "ad_hoc",
    gt_vocals_path: Path | None = None,
    gt_bgm_path: Path | None = None,
    min_sisdr_db: float = 12.0,
    max_bgm_leak_ratio: float = 0.05,
) -> AtomEvalResult:
    """Evaluate Atom 02 outputs against stem ground truth (SI-SDR/SDR) or reference-free."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []
    used_gt = False

    est_vocals_p = Path(result.vocals_path)
    est_bgm_p = Path(result.bgm_path)
    if not (est_vocals_p.exists() and est_bgm_p.exists()):
        return AtomEvalResult(
            atom="separate",
            provider=result.provider,
            status=CheckStatus.FAIL,
            metrics=[
                MetricItem(
                    name="stems_present",
                    value=False,
                    threshold="True",
                    status=CheckStatus.FAIL,
                )
            ],
            anomalies=[
                AnomalyItem(
                    case_id=case_id,
                    atom="separate",
                    location="output_files",
                    reason="Vocals or BGM output file is missing.",
                    severity=CheckStatus.FAIL,
                )
            ],
            elapsed_sec=result.elapsed_sec,
        )

    est_vocals = _load_mono_f32(est_vocals_p)
    est_bgm = _load_mono_f32(est_bgm_p)

    if gt_vocals_path is not None and gt_vocals_path.exists():
        used_gt = True
        gt_v = _load_mono_f32(gt_vocals_path)
        v_sisdr = round(compute_si_sdr_db(est_vocals, gt_v), 2)
        v_sdr = round(compute_sdr_db(est_vocals, gt_v), 2)
        v_status = (
            CheckStatus.PASS
            if v_sisdr >= min_sisdr_db
            else (CheckStatus.WARN if v_sisdr >= min_sisdr_db - 3.0 else CheckStatus.FAIL)
        )
        metrics.append(
            MetricItem(
                name="vocals_si_sdr_db",
                value=v_sisdr,
                unit="dB",
                threshold=f">= {min_sisdr_db} dB",
                higher_is_better=True,
                status=v_status,
            )
        )
        metrics.append(
            MetricItem(
                name="vocals_sdr_db",
                value=v_sdr,
                unit="dB",
                higher_is_better=True,
                status=CheckStatus.PASS,
            )
        )
        if v_status != CheckStatus.PASS:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="separate",
                    location="vocals",
                    reason=f"Vocals SI-SDR {v_sisdr} dB below threshold {min_sisdr_db} dB",
                    severity=v_status,
                    artifact_path=str(est_vocals_p),
                )
            )

    if gt_bgm_path is not None and gt_bgm_path.exists():
        used_gt = True
        gt_b = _load_mono_f32(gt_bgm_path)
        b_sisdr = round(compute_si_sdr_db(est_bgm, gt_b), 2)
        b_status = (
            CheckStatus.PASS
            if b_sisdr >= min_sisdr_db - 2.0
            else (CheckStatus.WARN if b_sisdr >= min_sisdr_db - 5.0 else CheckStatus.FAIL)
        )
        metrics.append(
            MetricItem(
                name="bgm_si_sdr_db",
                value=b_sisdr,
                unit="dB",
                threshold=f">= {min_sisdr_db - 2.0} dB",
                higher_is_better=True,
                status=b_status,
            )
        )
        if b_status != CheckStatus.PASS:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="separate",
                    location="bgm",
                    reason=f"BGM SI-SDR {b_sisdr} dB indicates vocal leakage or music distortion",
                    severity=b_status,
                    artifact_path=str(est_bgm_p),
                )
            )

    if not used_gt:
        leak = round(estimate_vocal_band_leak_ratio(est_bgm), 4)
        leak_status = CheckStatus.PASS if leak <= max_bgm_leak_ratio else CheckStatus.WARN
        metrics.append(
            MetricItem(
                name="bgm_vocal_band_leak_ratio",
                value=leak,
                threshold=f"<= {max_bgm_leak_ratio}",
                higher_is_better=False,
                status=leak_status,
            )
        )

    vocals_rms_db = round(float(20.0 * np.log10(np.sqrt(np.mean(est_vocals**2) + 1e-12))), 1)
    metrics.append(
        MetricItem(
            name="vocals_rms_dbfs",
            value=vocals_rms_db,
            unit="dBFS",
            status=CheckStatus.PASS if vocals_rms_db > -45.0 else CheckStatus.FAIL,
        )
    )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="separate",
        provider=result.provider,
        status=overall,
        used_ground_truth=used_gt,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=result.elapsed_sec,
    )
