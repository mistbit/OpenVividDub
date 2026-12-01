"""Automated objective & AI-judge evaluators for all 8 OpenVividDub atomic capabilities."""

from open_vivid_dub.evals.dub_eval import evaluate_dub
from open_vivid_dub.evals.erase_eval import evaluate_detect_subs, evaluate_erase
from open_vivid_dub.evals.mix_eval import evaluate_mix
from open_vivid_dub.evals.render_eval import evaluate_render
from open_vivid_dub.evals.separate_eval import compute_sdr_db, compute_si_sdr_db, evaluate_separate
from open_vivid_dub.evals.transcribe_eval import (
    compute_cer_mixed,
    compute_der,
    evaluate_transcribe,
    parse_rttm,
)
from open_vivid_dub.evals.translate_eval import (
    compute_chrf,
    evaluate_translate,
    run_gemba_mqm_judge,
)

__all__ = [
    "compute_cer_mixed",
    "compute_chrf",
    "compute_der",
    "compute_sdr_db",
    "compute_si_sdr_db",
    "evaluate_detect_subs",
    "evaluate_dub",
    "evaluate_erase",
    "evaluate_mix",
    "evaluate_render",
    "evaluate_separate",
    "evaluate_transcribe",
    "evaluate_translate",
    "parse_rttm",
    "run_gemba_mqm_judge",
]
