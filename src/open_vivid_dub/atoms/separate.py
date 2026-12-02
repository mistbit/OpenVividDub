"""Atom 02 (`separate`): Vocal vs BGM/SFX separation with pluggable providers & memory control."""

from __future__ import annotations

import time
import wave
from pathlib import Path

from open_vivid_dub.config import get_settings
from open_vivid_dub.evals.separate_eval import evaluate_separate
from open_vivid_dub.providers.base import BaseSeparator
from open_vivid_dub.providers.separators import SEPARATOR_REGISTRY, _standardize_wav
from open_vivid_dub.schemas import AtomEvalResult, SeparateResult


def bypass_separate(input_audio: Path, output_dir: Path) -> SeparateResult:
    """Bypass vocal/BGM separation for dry speech videos (vocals=input, bgm=silence)."""
    t0 = time.perf_counter()
    src = input_audio.resolve()
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    vocals_path = _standardize_wav(src, out / "vocals.wav")
    with wave.open(str(vocals_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()

    bgm_path = out / "bgm.wav"
    chunk_frames = sr * 10
    zero_chunk = b"\x00" * (chunk_frames * ch * sw)
    with wave.open(str(bgm_path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        remaining = nframes
        while remaining > 0:
            take = min(remaining, chunk_frames)
            if take == chunk_frames:
                wf.writeframes(zero_chunk)
            else:
                wf.writeframes(b"\x00" * (take * ch * sw))
            remaining -= take

    duration_sec = round(float(nframes / max(1, sr)), 4)
    res = SeparateResult(
        provider="bypass",
        input_audio_path=str(src),
        vocals_path=str(vocals_path),
        bgm_path=str(bgm_path),
        sample_rate=sr,
        duration_sec=duration_sec,
        elapsed_sec=round(time.perf_counter() - t0, 3),
    )
    (out / "separate_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res


def separate(
    input_audio: Path,
    output_dir: Path,
    *,
    provider: str | None = None,
    model_filename: str | None = None,
    separator_instance: BaseSeparator | None = None,
    release_memory: bool = True,
    skip: bool = False,
) -> SeparateResult:
    """Separate vocals and BGM/SFX into standard 48kHz stereo `vocals.wav` & `bgm.wav`.

    Args:
        input_audio: Input audio file (typically `source_audio_48k.wav` from Atom 01).
        output_dir: Directory where `vocals.wav`, `bgm.wav`, and `separate_result.json` are saved.
        provider: Registered provider name (e.g. `mel_band_roformer`, `bs_roformer`, `htdemucs`).
        model_filename: Optional explicit checkpoint filename override.
        separator_instance: Optional pre-loaded `BaseSeparator` for batch reuse without reloading.
        release_memory: Release GPU/unified memory after completion (ignored if instance passed in).
        skip: When True, bypass separation (pure speech videos) and emit silent BGM track.
    """
    if skip:
        return bypass_separate(input_audio, output_dir)

    owns_instance = separator_instance is None
    if separator_instance is None:
        provider_name = provider or get_settings().separator_provider
        kwargs: dict[str, object] = {}
        if model_filename is not None:
            kwargs["model_filename"] = model_filename
        separator_instance = SEPARATOR_REGISTRY.create(provider_name, **kwargs)

    try:
        return separator_instance.separate(input_audio, output_dir)
    finally:
        if owns_instance and release_memory and hasattr(separator_instance, "unload"):
            separator_instance.unload()  # type: ignore[attr-defined]


def verify_separate(
    result: SeparateResult,
    *,
    case_id: str = "ad_hoc",
    gt_vocals_path: Path | None = None,
    gt_bgm_path: Path | None = None,
    min_sisdr_db: float = 12.0,
) -> AtomEvalResult:
    """Verify Atom 02 outputs via SI-SDR/SDR (with GT) or speech-band leak (reference-free)."""
    return evaluate_separate(
        result,
        case_id=case_id,
        gt_vocals_path=gt_vocals_path,
        gt_bgm_path=gt_bgm_path,
        min_sisdr_db=min_sisdr_db,
    )
