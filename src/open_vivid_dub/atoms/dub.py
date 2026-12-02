"""Atom 05 (`dub`): Zero-shot cross-lingual voice-cloning speech synthesis & verification."""

from __future__ import annotations

import wave
from collections.abc import Callable, Iterable
from pathlib import Path

from open_vivid_dub.config import Settings, get_settings
from open_vivid_dub.evals.dub_eval import enrich_dub_metrics, evaluate_dub
from open_vivid_dub.providers.base import BaseDubber
from open_vivid_dub.providers.dubbers import DUBBER_REGISTRY
from open_vivid_dub.schemas import (
    AtomEvalResult,
    DubManifest,
    DubSegment,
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
    segment_ids: Iterable[str] | None = None,
    existing_manifest: DubManifest | Path | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> DubManifest:
    """Synthesize voice-cloned speech clips for every (or selected) segment in a `TranslatedDoc`.

    Args:
        translated: `TranslatedDoc` instance or path to `translation_<lang>.json` from Atom 04.
        speaker_refs: List of `SpeakerRef`, `TranscriptDoc`, `transcript.json`, or `speaker_refs/`.
        output_dir: Directory where `segments/*.wav` and `dub_manifest.json` are persisted.
        provider: Registered dubber provider (`qwen3_mlx`, `qwen3_mlx_icl`, `chatterbox_mlx`).
        model_id: Optional HuggingFace model ID override.
        dubber_instance: Optional pre-instantiated `BaseDubber` reused across benchmark cases.
        release_memory: Free MLX GPU cache after synthesis (set False when reusing in a batch).
        segment_ids: Optional subset of segment IDs to synthesize incrementally while preserving
            all other existing segments from `dub_manifest.json`.
        existing_manifest: Optional existing `DubManifest` (or path) to merge with on partial dub.
        progress_callback: Optional `(current, total, segment_id)` callback during synthesis.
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

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "dub_manifest.json"

    target_ids: set[str] | None = set(segment_ids) if segment_ids is not None else None
    prev_manifest: DubManifest | None = None
    if target_ids is not None:
        if isinstance(existing_manifest, DubManifest):
            prev_manifest = existing_manifest
        elif isinstance(existing_manifest, Path) and existing_manifest.exists():
            prev_manifest = DubManifest.model_validate_json(
                existing_manifest.read_text(encoding="utf-8")
            )
        elif manifest_path.exists():
            prev_manifest = DubManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )

    doc_to_run = (
        doc.model_copy(
            update={"segments": [s for s in doc.segments if s.segment_id in target_ids]}
        )
        if target_ids is not None
        else doc
    )

    if target_ids is not None and not doc_to_run.segments and prev_manifest is not None:
        return prev_manifest

    owned = dubber_instance is None
    if dubber_instance is None:
        provider_name = provider or get_settings().dub_provider
        init_kwargs: dict[str, object] = {}
        if model_id is not None:
            init_kwargs["model_id"] = model_id
        dubber_instance = DUBBER_REGISTRY.create(provider_name, **init_kwargs)

    prev_cb = getattr(dubber_instance, "progress_callback", None)
    if progress_callback is not None and hasattr(dubber_instance, "progress_callback"):
        dubber_instance.progress_callback = progress_callback  # type: ignore[attr-defined]
    try:
        partial_manifest = dubber_instance.dub(doc_to_run, refs, out)
    finally:
        if progress_callback is not None and hasattr(dubber_instance, "progress_callback"):
            dubber_instance.progress_callback = prev_cb  # type: ignore[attr-defined]
        if release_memory and owned and hasattr(dubber_instance, "release"):
            dubber_instance.release()

    if target_ids is not None and prev_manifest is not None:
        new_by_id = {s.segment_id: s for s in partial_manifest.segments}
        old_by_id = {s.segment_id: s for s in prev_manifest.segments}
        merged_segments: list[DubSegment] = []
        for tseg in doc.segments:
            if not tseg.translated_text.strip():
                continue
            if tseg.segment_id in new_by_id:
                merged_segments.append(new_by_id[tseg.segment_id])
            elif tseg.segment_id in old_by_id:
                old_seg = old_by_id[tseg.segment_id]
                merged_segments.append(
                    old_seg.model_copy(
                        update={
                            "speaker_id": tseg.speaker_id,
                            "text": tseg.translated_text.strip(),
                            "target_start_sec": tseg.start_sec,
                            "target_end_sec": tseg.end_sec,
                        }
                    )
                )
        manifest = DubManifest(
            provider=partial_manifest.provider or prev_manifest.provider,
            target_lang=doc.target_lang,
            segments=merged_segments,
            elapsed_sec=round(partial_manifest.elapsed_sec, 3),
            estimated_cost_cny=round(
                prev_manifest.estimated_cost_cny + partial_manifest.estimated_cost_cny, 4
            ),
        )
    else:
        manifest = partial_manifest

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
