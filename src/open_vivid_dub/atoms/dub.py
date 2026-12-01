"""Atom 05 (`dub`): Zero-shot cross-lingual voice-cloning speech synthesis & verification."""

from __future__ import annotations

import wave
from pathlib import Path

from open_vivid_dub.config import Settings, get_settings
from open_vivid_dub.evals.dub_eval import enrich_dub_metrics, evaluate_dub
from open_vivid_dub.providers.base import BaseDubber
from open_vivid_dub.providers.dubbers import DUBBER_REGISTRY
from open_vivid_dub.schemas import (
    AtomEvalResult,
    DubManifest,
    SpeakerRef,
    TranscriptDoc,
    TranslatedDoc,
)


def _wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
    return max(0.01, float(n / max(1, sr)))


def load_speaker_refs(source: list[SpeakerRef] | TranscriptDoc | Path) -> list[SpeakerRef]:
    """Resolve `SpeakerRef` list from in-memory objects, `transcript.json`, or `speaker_refs/`."""
    if isinstance(source, list):
        return source
    if isinstance(source, TranscriptDoc):
        return list(source.speaker_refs)
    p = Path(source)
    if p.is_file() and p.suffix.lower() == ".json":
        doc = TranscriptDoc.model_validate_json(p.read_text(encoding="utf-8"))
        return list(doc.speaker_refs)
    if p.is_file() and p.suffix.lower() == ".wav":
        return [
            SpeakerRef(
                speaker_id=p.stem,
                audio_path=str(p.resolve()),
                duration_sec=round(_wav_duration_sec(p), 3),
            )
        ]
    if p.is_dir():
        refs: list[SpeakerRef] = []
        for wav_file in sorted(p.glob("*.wav")):
            refs.append(
                SpeakerRef(
                    speaker_id=wav_file.stem,
                    audio_path=str(wav_file.resolve()),
                    duration_sec=round(_wav_duration_sec(wav_file), 3),
                )
            )
        return refs
    raise FileNotFoundError(f"Speaker reference source not found: {p}")


def dub(
    translated: TranslatedDoc | Path,
    speaker_refs: list[SpeakerRef] | TranscriptDoc | Path,
    output_dir: Path,
    *,
    provider: str | None = None,
    model_id: str | None = None,
    dubber_instance: BaseDubber | None = None,
    release_memory: bool = True,
) -> DubManifest:
    """Synthesize voice-cloned speech clips for every segment in a `TranslatedDoc`.

    Args:
        translated: `TranslatedDoc` instance or path to `translation_<lang>.json` from Atom 04.
        speaker_refs: List of `SpeakerRef`, `TranscriptDoc`, `transcript.json`, or `speaker_refs/`.
        output_dir: Directory where `segments/*.wav` and `dub_manifest.json` are persisted.
        provider: Registered dubber provider (`qwen3_mlx`, `qwen3_mlx_icl`, `chatterbox_mlx`).
        model_id: Optional HuggingFace model ID override.
        dubber_instance: Optional pre-instantiated `BaseDubber` reused across benchmark cases.
        release_memory: Free MLX GPU cache after synthesis (set False when reusing in a batch).
    """
    doc = (
        TranslatedDoc.model_validate_json(translated.read_text(encoding="utf-8"))
        if isinstance(translated, Path)
        else translated
    )
    refs = load_speaker_refs(speaker_refs)
    if not refs:
        raise ValueError(
            "At least one clean speaker reference WAV is required for voice-cloned dubbing."
        )

    owned = dubber_instance is None
    if dubber_instance is None:
        provider_name = provider or get_settings().dub_provider
        init_kwargs: dict[str, object] = {}
        if model_id is not None:
            init_kwargs["model_id"] = model_id
        dubber_instance = DUBBER_REGISTRY.create(provider_name, **init_kwargs)

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        manifest = dubber_instance.dub(doc, refs, out)
    finally:
        if release_memory and owned and hasattr(dubber_instance, "release"):
            dubber_instance.release()

    manifest_path = out / "dub_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def verify_dub(
    manifest: DubManifest | Path,
    *,
    speaker_refs: list[SpeakerRef] | None = None,
    case_id: str = "ad_hoc",
    max_roundtrip_wer: float = 0.05,
    min_speaker_sim: float = 0.65,
    max_duration_ratio: float = 1.25,
    compute_wer: bool = False,
    compute_sim: bool = False,
    manifest_path: Path | None = None,
    settings: Settings | None = None,
) -> AtomEvalResult:
    """Verify Atom 05 acoustic hygiene, duration fit, and optional round-trip WER + speaker SIM."""
    if isinstance(manifest, Path):
        manifest_path = manifest_path or manifest
        doc = DubManifest.model_validate_json(manifest.read_text(encoding="utf-8"))
    else:
        doc = manifest

    if compute_wer or compute_sim:
        doc = enrich_dub_metrics(
            doc,
            speaker_refs,
            compute_wer=compute_wer,
            compute_sim=compute_sim,
            manifest_path=manifest_path,
            settings=settings,
        )

    return evaluate_dub(
        doc,
        case_id=case_id,
        max_roundtrip_wer=max_roundtrip_wer,
        min_speaker_sim=min_speaker_sim,
        max_duration_ratio=max_duration_ratio,
    )
