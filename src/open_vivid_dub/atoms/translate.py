"""Atom 04 (`translate`): Context-, glossary-, & duration-aware spoken dubbing translation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from open_vivid_dub.config import Settings, get_settings
from open_vivid_dub.evals.translate_eval import evaluate_translate
from open_vivid_dub.lang import validate_supported_lang
from open_vivid_dub.providers.base import BaseTranslator
from open_vivid_dub.providers.translators import TRANSLATOR_REGISTRY
from open_vivid_dub.schemas import AtomEvalResult, TranscriptDoc, TranslatedDoc


def translate(
    transcript: TranscriptDoc | Path,
    output_dir: Path | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    target_lang: str = "en",
    glossary: dict[str, str] | None = None,
    category: Literal["knowledge", "drama", "mixed"] = "knowledge",
    max_cps_ratio: float | None = None,
    translator_instance: BaseTranslator | None = None,
) -> TranslatedDoc:
    """Translate a `TranscriptDoc` into duration-budgeted spoken dubbing lines.

    Args:
        transcript: `TranscriptDoc` instance or path to `transcript.json` from Atom 03.
        output_dir: Optional directory where `translation_<target_lang>.json` is persisted.
        provider: Registered translator name (`openai_compat`, `deepseek`).
        model: Optional LLM model ID override.
        target_lang: Target ISO language code (default `"en"`).
        glossary: Optional source->target glossary terms enforced verbatim.
        category: Content genre (`knowledge`, `drama`, `mixed`) guiding spoken style.
        max_cps_ratio: Optional CPS ceiling ratio triggering Step 3 auto-compression rewrites.
        translator_instance: Optional pre-instantiated `BaseTranslator` for batch reuse.
    """
    norm_target_lang = validate_supported_lang(target_lang, default="en")
    doc = (
        TranscriptDoc.model_validate_json(transcript.read_text(encoding="utf-8"))
        if isinstance(transcript, Path)
        else transcript
    )

    if translator_instance is None:
        provider_name = provider or get_settings().translate_provider
        init_kwargs: dict[str, object] = {}
        if model is not None:
            init_kwargs["model"] = model
        if max_cps_ratio is not None:
            init_kwargs["max_cps_ratio"] = max_cps_ratio
        translator_instance = TRANSLATOR_REGISTRY.create(provider_name, **init_kwargs)

    call_kwargs: dict[str, object] = {
        "target_lang": norm_target_lang,
        "glossary": glossary,
        "category": category,
    }
    if max_cps_ratio is not None:
        import inspect

        sig = inspect.signature(translator_instance.translate)
        if "max_cps_ratio" in sig.parameters:
            call_kwargs["max_cps_ratio"] = max_cps_ratio

    translated = translator_instance.translate(doc, **call_kwargs)  # type: ignore[arg-type]

    if output_dir is not None:
        out = output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        out_file = out / f"translation_{norm_target_lang}.json"
        out_file.write_text(translated.model_dump_json(indent=2), encoding="utf-8")
    return translated


def verify_translate(
    doc: TranslatedDoc | Path,
    *,
    case_id: str = "ad_hoc",
    category: str = "knowledge",
    glossary: dict[str, str] | None = None,
    gt_translation_path: Path | None = None,
    max_cps_ratio: float = 1.25,
    min_mqm_score: float = 82.0,
    enable_llm_judge: bool = False,
    settings: Settings | None = None,
) -> AtomEvalResult:
    """Verify Atom 04 timing/CPS, glossary compliance, chrF vs ref, and cross-family GEMBA-MQM."""
    translated = (
        TranslatedDoc.model_validate_json(doc.read_text(encoding="utf-8"))
        if isinstance(doc, Path)
        else doc
    )
    return evaluate_translate(
        translated,
        case_id=case_id,
        category=category,
        glossary=glossary,
        gt_translation_path=gt_translation_path,
        max_cps_ratio=max_cps_ratio,
        min_mqm_score=min_mqm_score,
        enable_llm_judge=enable_llm_judge,
        settings=settings,
    )
