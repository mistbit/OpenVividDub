"""Automated benchmark runner, synthetic fixture builder, and Markdown report generator."""

from open_vivid_dub.bench.loader import CaseAvailability, discover_cases, inspect_case, load_case
from open_vivid_dub.bench.report import render_markdown_report, save_report
from open_vivid_dub.bench.runner import run_benchmark
from open_vivid_dub.bench.synthesizer import create_synthetic_video

__all__ = [
    "CaseAvailability",
    "create_synthetic_video",
    "discover_cases",
    "inspect_case",
    "load_case",
    "render_markdown_report",
    "run_benchmark",
    "save_report",
]
