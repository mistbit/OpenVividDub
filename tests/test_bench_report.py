"""Tests for benchmark runner, case discovery, and Markdown regression diff report."""

from __future__ import annotations

from pathlib import Path

from open_vivid_dub.bench.loader import discover_cases
from open_vivid_dub.bench.report import render_markdown_report
from open_vivid_dub.bench.runner import run_benchmark
from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.schemas import (
    AtomEvalResult,
    BenchmarkRunSummary,
    CaseEvalSummary,
    CheckStatus,
    MetricItem,
)


def test_discover_repo_benchmark_cases() -> None:
    repo_bench = Path(__file__).resolve().parent.parent / "benchmarks"
    cases = discover_cases(repo_bench)
    ids = {c.spec.id for c in cases}
    assert "tc01_knowledge_clean" in ids
    assert "tc03_drama_dialogue_overlap" in ids
    assert "tc06_real_short_bovtext" in ids


def test_run_benchmark_and_baseline_diff(tmp_path: Path) -> None:
    bench_root = tmp_path / "benchmarks"
    case_dir = bench_root / "cases" / "tc_unit"
    case_dir.mkdir(parents=True)
    create_synthetic_video(case_dir / "input.mp4", width=640, height=360, duration_sec=2.0)
    (case_dir / "case.yaml").write_text(
        "id: tc_unit\n"
        "title: Unit Smoke\n"
        "category: knowledge\n"
        'aspect_ratio: "16:9"\n'
        "thresholds:\n"
        "  ingest_av_drift_max_ms: 80.0\n",
        encoding="utf-8",
    )

    summary1, json1, md1 = run_benchmark(bench_root, work_root=tmp_path / "work1")
    assert summary1.overall_status == CheckStatus.PASS
    assert json1.exists() and md1.exists()

    summary2, _, md2 = run_benchmark(
        bench_root,
        baseline_summary_path=json1,
        work_root=tmp_path / "work2",
    )
    assert summary2.overall_status == CheckStatus.PASS
    report_text = md2.read_text(encoding="utf-8")
    assert "Baseline Compared" in report_text
    assert "av_duration_drift_ms" in report_text


def test_markdown_report_renders_regression_markers() -> None:
    base = BenchmarkRunSummary(
        run_id="base_001",
        timestamp_iso="2026-11-30T10:00:00+00:00",
        git_sha="aaa111",
        cases=[
            CaseEvalSummary(
                case_id="tc01",
                category="knowledge",
                status=CheckStatus.PASS,
                atom_results=[
                    AtomEvalResult(
                        atom="separate",
                        provider="roformer",
                        status=CheckStatus.PASS,
                        used_ground_truth=True,
                        metrics=[
                            MetricItem(
                                name="si_sdr_db",
                                value=13.0,
                                unit="dB",
                                higher_is_better=True,
                                status=CheckStatus.PASS,
                            )
                        ],
                    )
                ],
            )
        ],
    )
    cur = base.model_copy(deep=True)
    cur.run_id = "cur_002"
    cur.cases[0].atom_results[0].metrics[0].value = 14.5
    md = render_markdown_report(cur, baseline=base)
    assert "▲ +1.5dB" in md
