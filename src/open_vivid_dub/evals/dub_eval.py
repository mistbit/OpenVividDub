"""Atom 05 (`dub`) evaluator: Acoustic hygiene, duration fit, round-trip WER & WeSpeaker SIM."""

from __future__ import annotations

import gc
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

from open_vivid_dub.config import Settings, get_settings
from open_vivid_dub.evals.transcribe_eval import compute_cer_mixed
from open_vivid_dub.lang import is_cjk_lang, normalize_lang_code
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    DubManifest,
    MetricItem,
    SpeakerRef,
)

_DEFAULT_ROUNDTRIP_ASR_MODEL = "mlx-community/Qwen3-ASR-1.7B-8bit"
_DEFAULT_SPEAKER_EMB_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"

_SMALL_NUM_WORDS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
    "30": "thirty",
}


def normalize_english_for_wer(text: str) -> list[str]:
    """Normalize English text into word tokens for round-trip ASR WER evaluation."""
    s = (text or "").lower()
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2014", " ")
        .replace("\u2013", " ")
    )
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.replace("-", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    tokens: list[str] = []
    for tok in s.split():
        cleaned = tok.strip("'")
        if not cleaned:
            continue
        tokens.append(_SMALL_NUM_WORDS.get(cleaned, cleaned))
    return tokens


def compute_english_wer(hypothesis: str, reference: str) -> float:
    """Compute normalized word error rate between ASR hypothesis and target dubbing text."""
    ref_toks = normalize_english_for_wer(reference)
    hyp_toks = normalize_english_for_wer(hypothesis)
    if not ref_toks:
        return 0.0 if not hyp_toks else 1.0
    m, n = len(ref_toks), len(hyp_toks)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        r_tok = ref_toks[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if r_tok == hyp_toks[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(float(dp[n] / m), 4)


def compute_roundtrip_error_rate(
    hypothesis: str,
    reference: str,
    *,
    target_lang: str = "en",
) -> float:
    """Compute normalized round-trip WER (Latin) or mixed CER (CJK) for synthesized speech."""
    norm_lang = normalize_lang_code(target_lang, default="en")
    if is_cjk_lang(norm_lang):
        hyp, ref = hypothesis, reference
        if norm_lang == "zh":
            from open_vivid_dub.providers.transcribers import _to_simplified_zh

            hyp = _to_simplified_zh(hyp, "zh")
            ref = _to_simplified_zh(ref, "zh")
        return round(float(compute_cer_mixed(hyp, ref)), 4)
    return compute_english_wer(hypothesis, reference)


def _load_wav_mono_16k(wav_path: Path) -> np.ndarray:
    """Load a PCM WAV as 16kHz float32 mono array using stdlib wave + scipy resampling."""
    from math import gcd

    from scipy.signal import resample_poly  # type: ignore[import-untyped]

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {wav_path}")
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1, dtype=np.float32)
    if sr != 16000 and arr.size > 0:
        g = gcd(int(sr), 16000)
        arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def compute_roundtrip_wers(
    manifest: DubManifest,
    *,
    asr_model_id: str = _DEFAULT_ROUNDTRIP_ASR_MODEL,
) -> dict[str, float]:
    """Transcribe synthesized English WAVs via local MLX Qwen3-ASR to measure round-trip WER."""
    if not manifest.segments:
        return {}
    from mlx_audio.stt import load as load_stt  # type: ignore[import-untyped]

    lang_map = {
        "en": "English",
        "zh": "Chinese",
    }
    norm_lang = normalize_lang_code(manifest.target_lang, default="en")
    asr_lang = lang_map.get(norm_lang, "English")
    model = load_stt(asr_model_id)
    wers: dict[str, float] = {}
    try:
        for seg in manifest.segments:
            p = Path(seg.audio_path)
            if not p.exists() or p.stat().st_size == 0:
                continue
            res: Any = model.generate(str(p), language=asr_lang)
            hyp = str(getattr(res, "text", res) or "").strip()
            wers[seg.segment_id] = compute_roundtrip_error_rate(
                hyp, seg.text, target_lang=norm_lang
            )
    finally:
        del model
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-untyped]

            mx.clear_cache()
        except Exception:
            pass
    return wers


def compute_speaker_cosine_sims(
    manifest: DubManifest,
    speaker_refs: list[SpeakerRef],
    *,
    settings: Settings | None = None,
) -> dict[str, float]:
    """Compute cross-lingual WeSpeaker ResNet34-LM cosine similarity between ref & dubbed clips."""
    if not manifest.segments or not speaker_refs:
        return {}
    import torch
    from pyannote.audio.pipelines.speaker_verification import (  # type: ignore[import-untyped]
        PretrainedSpeakerEmbedding,
    )

    cfg = settings or get_settings()
    emb_model = PretrainedSpeakerEmbedding(_DEFAULT_SPEAKER_EMB_MODEL, token=cfg.hf_token)

    def _embed(path: Path, model_fn: Any) -> np.ndarray | None:
        arr = _load_wav_mono_16k(path)
        if arr.size < 1600:
            return None
        if arr.size < 8000:
            arr = np.pad(arr, (0, 8000 - arr.size))
        tensor = torch.from_numpy(arr[None, None, :])
        vec = np.asarray(model_fn(tensor), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8 or not np.isfinite(norm):
            return None
        return vec / norm

    sims: dict[str, float] = {}
    try:
        ref_embs: dict[str, np.ndarray] = {}
        fallback_emb: np.ndarray | None = None
        for ref in speaker_refs:
            rp = Path(ref.audio_path)
            if rp.exists():
                vec = _embed(rp, emb_model)
                if vec is not None:
                    ref_embs[ref.speaker_id] = vec
                    if fallback_emb is None:
                        fallback_emb = vec

        if not ref_embs:
            return {}

        for seg in manifest.segments:
            p = Path(seg.audio_path)
            ref_vec = ref_embs.get(seg.speaker_id, fallback_emb)
            if ref_vec is None or not p.exists() or p.stat().st_size == 0:
                continue
            dub_vec = _embed(p, emb_model)
            if dub_vec is not None:
                sims[seg.segment_id] = round(float(np.dot(ref_vec, dub_vec)), 4)
    finally:
        del emb_model
        gc.collect()
    return sims


def enrich_dub_metrics(
    manifest: DubManifest,
    speaker_refs: list[SpeakerRef] | None = None,
    *,
    compute_wer: bool = True,
    compute_sim: bool = True,
    manifest_path: Path | None = None,
    settings: Settings | None = None,
) -> DubManifest:
    """Populate `roundtrip_wer` and `speaker_sim` on each DubSegment and optionally persist JSON."""
    wers = compute_roundtrip_wers(manifest) if compute_wer else {}
    sims = (
        compute_speaker_cosine_sims(manifest, speaker_refs, settings=settings)
        if (compute_sim and speaker_refs)
        else {}
    )
    updated_segs = [
        seg.model_copy(
            update={
                "roundtrip_wer": wers.get(seg.segment_id, seg.roundtrip_wer),
                "speaker_sim": sims.get(seg.segment_id, seg.speaker_sim),
            }
        )
        for seg in manifest.segments
    ]
    enriched = manifest.model_copy(update={"segments": updated_segs})
    if manifest_path is not None:
        manifest_path.write_text(enriched.model_dump_json(indent=2), encoding="utf-8")
    return enriched


def _inspect_wav_hygiene(wav_path: Path) -> tuple[float, float, float]:
    """Return `(duration_sec, rms_dbfs, clipping_ratio)` for a PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if n_frames == 0:
        return 0.0, -100.0, 0.0
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(arr**2) + 1e-12)))
    clipping = float(np.mean(np.abs(arr) >= 0.995))
    return n_frames / sr, rms_db, clipping


def evaluate_dub(
    manifest: DubManifest,
    *,
    case_id: str = "ad_hoc",
    max_roundtrip_wer: float = 0.05,
    min_speaker_sim: float = 0.65,
    max_duration_ratio: float = 1.25,
) -> AtomEvalResult:
    """Evaluate Atom 05 synthesized segments for clipping, dead audio, timing, WER & speaker SIM."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    if not manifest.segments:
        return AtomEvalResult(
            atom="dub",
            provider=manifest.provider,
            status=CheckStatus.FAIL,
            metrics=[MetricItem(name="dub_segment_count", value=0, status=CheckStatus.FAIL)],
            anomalies=[
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location="manifest",
                    reason="No dubbed segments present in manifest.",
                    severity=CheckStatus.FAIL,
                )
            ],
            elapsed_sec=manifest.elapsed_sec,
            estimated_cost_cny=manifest.estimated_cost_cny,
        )

    dead_count = 0
    clipping_max = 0.0
    dur_ratios: list[float] = []
    wers: list[float] = []
    sims: list[float] = []

    for seg in manifest.segments:
        p = Path(seg.audio_path)
        if not p.exists() or p.stat().st_size == 0:
            dead_count += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location=seg.segment_id,
                    reason="Missing or empty synthesized WAV.",
                    severity=CheckStatus.FAIL,
                )
            )
            continue

        actual_dur, rms_db, clip = _inspect_wav_hygiene(p)
        clipping_max = max(clipping_max, clip)
        if actual_dur < 0.15 or rms_db < -48.0:
            dead_count += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location=seg.segment_id,
                    reason=(
                        f"Dead/silent dubbed audio (dur={actual_dur:.2f}s, rms={rms_db:.1f}dBFS)"
                    ),
                    severity=CheckStatus.FAIL,
                    artifact_path=str(p),
                )
            )

        target_dur = max(0.3, seg.target_end_sec - seg.target_start_sec)
        ratio = actual_dur / target_dur
        dur_ratios.append(ratio)
        if ratio > max_duration_ratio:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="dub",
                    location=seg.segment_id,
                    reason=(
                        f"Dubbed audio overruns window: "
                        f"{actual_dur:.2f}s vs {target_dur:.2f}s ({ratio:.2f}x)"
                    ),
                    severity=CheckStatus.WARN,
                    artifact_path=str(p),
                )
            )

        if seg.roundtrip_wer is not None:
            wers.append(seg.roundtrip_wer)
            if seg.roundtrip_wer > max_roundtrip_wer:
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="dub",
                        location=seg.segment_id,
                        reason=(
                            f"Round-trip ASR WER {seg.roundtrip_wer:.2%} > {max_roundtrip_wer:.2%}"
                        ),
                        severity=CheckStatus.WARN,
                        artifact_path=str(p),
                    )
                )
        if seg.speaker_sim is not None:
            sims.append(seg.speaker_sim)
            if seg.speaker_sim < min_speaker_sim:
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="dub",
                        location=seg.segment_id,
                        reason=(
                            f"Low cross-lingual speaker SIM {seg.speaker_sim:.3f} "
                            f"< {min_speaker_sim:.2f}"
                        ),
                        severity=CheckStatus.WARN,
                        artifact_path=str(p),
                    )
                )

    metrics.append(
        MetricItem(
            name="dead_or_missing_segments",
            value=dead_count,
            threshold="== 0",
            higher_is_better=False,
            status=CheckStatus.PASS if dead_count == 0 else CheckStatus.FAIL,
        )
    )
    metrics.append(
        MetricItem(
            name="max_clipping_ratio",
            value=round(clipping_max, 5),
            threshold="<= 0.005",
            higher_is_better=False,
            status=CheckStatus.PASS if clipping_max <= 0.005 else CheckStatus.WARN,
        )
    )
    p95_dur = round(float(np.percentile(dur_ratios, 95)), 3) if dur_ratios else 0.0
    metrics.append(
        MetricItem(
            name="duration_ratio_p95",
            value=p95_dur,
            unit="x",
            threshold=f"<= {max_duration_ratio}x",
            higher_is_better=False,
            status=CheckStatus.PASS if p95_dur <= max_duration_ratio else CheckStatus.WARN,
        )
    )
    if wers:
        mean_wer = round(float(np.mean(wers)), 4)
        metrics.append(
            MetricItem(
                name="roundtrip_wer_mean",
                value=mean_wer,
                threshold=f"<= {max_roundtrip_wer}",
                higher_is_better=False,
                status=CheckStatus.PASS if mean_wer <= max_roundtrip_wer else CheckStatus.WARN,
            )
        )
    if sims:
        mean_sim = round(float(np.mean(sims)), 4)
        metrics.append(
            MetricItem(
                name="speaker_cosine_sim_mean",
                value=mean_sim,
                threshold=f">= {min_speaker_sim}",
                higher_is_better=True,
                status=CheckStatus.PASS if mean_sim >= min_speaker_sim else CheckStatus.WARN,
            )
        )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="dub",
        provider=manifest.provider,
        status=overall,
        used_ground_truth=bool(wers or sims),
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=manifest.elapsed_sec,
        estimated_cost_cny=manifest.estimated_cost_cny,
    )
