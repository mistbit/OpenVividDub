"""Atom 03 (`transcribe`): Speech ASR, word timestamps, speaker diarization & clean ref clips."""

from __future__ import annotations

from pathlib import Path

from open_vivid_dub.config import get_settings
from open_vivid_dub.evals.transcribe_eval import evaluate_transcribe
from open_vivid_dub.providers.base import BaseTranscriber
from open_vivid_dub.providers.transcribers import TRANSCRIBER_REGISTRY
from open_vivid_dub.schemas import AtomEvalResult, TranscriptDoc


def transcribe(
    vocals_audio: Path,
    output_dir: Path,
    *,
    provider: str | None = None,
    model_repo: str | None = None,
    language: str | None = "zh",
    diarize: bool = True,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    transcriber_instance: BaseTranscriber | None = None,
    release_memory: bool = True,
) -> TranscriptDoc:
    """Transcribe vocals with word timestamps, speaker labels, and per-speaker reference clips.

    Args:
        vocals_audio: Clean vocals WAV (from Atom 02) or mono/stereo speech media.
        output_dir: Directory where `transcript.json`, `diarization.rttm`, and `speaker_refs/` go.
        provider: Registered provider name (e.g. `mlx_whisper`, `mlx_whisper_v3`).
        model_repo: Optional HuggingFace repo / local MLX model path override.
        language: Source language code (default `"zh"`; pass `None` for auto-detect).
        diarize: Run local Pyannote 3.1 speaker diarization.
        min_speakers: Optional lower bound on speaker count (leave `None` for automatic).
        max_speakers: Optional upper bound on speaker count (leave `None` for automatic).
        transcriber_instance: Optional pre-loaded `BaseTranscriber` for batch reuse.
        release_memory: Release MLX + MPS GPU memory after completion (ignored if instance passed).
    """
    owns_instance = transcriber_instance is None
    if transcriber_instance is None:
        provider_name = provider or get_settings().asr_provider
        kwargs: dict[str, object] = {}
        if model_repo is not None:
            kwargs["model_repo"] = model_repo
        transcriber_instance = TRANSCRIBER_REGISTRY.create(provider_name, **kwargs)

    try:
        call_kwargs: dict[str, object] = {"language": language, "diarize": diarize}
        if min_speakers is not None:
            call_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            call_kwargs["max_speakers"] = max_speakers
        return transcriber_instance.transcribe(vocals_audio, output_dir, **call_kwargs)  # type: ignore[arg-type]
    finally:
        if owns_instance and release_memory and hasattr(transcriber_instance, "unload"):
            transcriber_instance.unload()  # type: ignore[attr-defined]


def verify_transcribe(
    doc: TranscriptDoc,
    *,
    case_id: str = "ad_hoc",
    gt_transcript_path: Path | None = None,
    gt_rttm_path: Path | None = None,
    max_cer: float = 0.05,
    max_der: float = 0.10,
) -> AtomEvalResult:
    """Verify Atom 03 outputs via mixed CER, Hungarian-matched DER, and timing monotonicity."""
    return evaluate_transcribe(
        doc,
        case_id=case_id,
        gt_transcript_path=gt_transcript_path,
        gt_rttm_path=gt_rttm_path,
        max_cer=max_cer,
        max_der=max_der,
    )
