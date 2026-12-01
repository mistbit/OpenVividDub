"""Benchmark execution orchestrator over ready `benchmarks/cases/*` entries."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from open_vivid_dub.atoms.ingest import ingest, verify_ingest
from open_vivid_dub.bench.loader import CaseAvailability, discover_cases
from open_vivid_dub.bench.report import save_report
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    BenchmarkRunSummary,
    CaseEvalSummary,
    CheckStatus,
)

IMPLEMENTED_ATOMS = ("ingest",)


def _current_git_sha(cwd: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "uncommitted"


def _aggregate_status(statuses: list[CheckStatus]) -> CheckStatus:
    if not statuses:
        return CheckStatus.SKIP
    if CheckStatus.FAIL in statuses:
        return CheckStatus.FAIL
    if CheckStatus.WARN in statuses:
        return CheckStatus.WARN
    if all(s == CheckStatus.SKIP for s in statuses):
        return CheckStatus.SKIP
    return CheckStatus.PASS


def _run_case_atoms(
    case: CaseAvailability,
    atoms: list[str],
    run_work_dir: Path,
) -> CaseEvalSummary:
    if not case.is_ready or case.input_media is None:
        return CaseEvalSummary(
            case_id=case.spec.id,
            category=case.spec.category,
            status=CheckStatus.SKIP,
            atom_results=[
                AtomEvalResult(
                    atom=",".join(atoms),
                    status=CheckStatus.SKIP,
                )
            ],
        )

    case_work = run_work_dir / case.spec.id
    atom_results: list[AtomEvalResult] = []

    for atom in atoms:
        if atom == "ingest":
            res = ingest(case.input_media, case_work / "01_ingest")
            eval_res = verify_ingest(
                res,
                case_id=case.spec.id,
                max_av_drift_ms=case.spec.thresholds.ingest_av_drift_max_ms,
                expect_video=(case.spec.aspect_ratio != "audio"),
            )
            atom_results.append(eval_res)
        else:
            atom_results.append(
                AtomEvalResult(
                    atom=atom,
                    status=CheckStatus.SKIP,
                    anomalies=[
                        AnomalyItem(
                            case_id=case.spec.id,
                            atom=atom,
                            location="runner",
                            reason=f"Atom '{atom}' is not implemented yet.",
                            severity=CheckStatus.SKIP,
                        )
                    ],
                )
            )

    total_elapsed = round(sum(a.elapsed_sec for a in atom_results), 3)
    total_cost = round(sum(a.estimated_cost_cny for a in atom_results), 4)
    return CaseEvalSummary(
        case_id=case.spec.id,
        category=case.spec.category,
        status=_aggregate_status([a.status for a in atom_results]),
        atom_results=atom_results,
        total_elapsed_sec=total_elapsed,
        total_cost_cny=total_cost,
    )


def run_benchmark(
    benchmarks_root: Path,
    *,
    case_ids: list[str] | None = None,
    atoms: list[str] | None = None,
    baseline_summary_path: Path | None = None,
    work_root: Path | None = None,
) -> tuple[BenchmarkRunSummary, Path, Path]:
    """Execute specified atoms across discovered cases and persist summary.json + report.md."""
    root = benchmarks_root.resolve()
    selected_atoms = atoms or list(IMPLEMENTED_ATOMS)
    discovered = discover_cases(root)
    if case_ids:
        wanted = set(case_ids)
        discovered = [c for c in discovered if c.spec.id in wanted]

    now = datetime.now(UTC)
    git_sha = _current_git_sha(root.parent)
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{git_sha}"
    report_dir = root / "reports" / run_id
    run_work_dir = (work_root or (root.parent / "work" / "bench" / run_id)).resolve()

    case_summaries: list[CaseEvalSummary] = []
    all_anomalies: list[AnomalyItem] = []

    for case in discovered:
        cs = _run_case_atoms(case, selected_atoms, run_work_dir)
        case_summaries.append(cs)
        for atom_res in cs.atom_results:
            all_anomalies.extend(atom_res.anomalies)

    # Sort anomalies: FAIL first, then WARN, then SKIP
    severity_rank = {
        CheckStatus.FAIL: 0,
        CheckStatus.WARN: 1,
        CheckStatus.SKIP: 2,
        CheckStatus.PASS: 3,
    }
    all_anomalies.sort(key=lambda a: severity_rank.get(a.severity, 99))

    summary = BenchmarkRunSummary(
        run_id=run_id,
        timestamp_iso=now.isoformat(timespec="seconds"),
        git_sha=git_sha,
        providers={"ingest": "ffmpeg+ffprobe"},
        overall_status=_aggregate_status([c.status for c in case_summaries]),
        cases=case_summaries,
        top_anomalies=all_anomalies[:10],
        total_elapsed_sec=round(sum(c.total_elapsed_sec for c in case_summaries), 3),
        total_cost_cny=round(sum(c.total_cost_cny for c in case_summaries), 4),
    )

    baseline: BenchmarkRunSummary | None = None
    if baseline_summary_path is not None and baseline_summary_path.exists():
        baseline = BenchmarkRunSummary.model_validate_json(
            baseline_summary_path.read_text(encoding="utf-8")
        )

    json_path, md_path = save_report(summary, report_dir, baseline=baseline)
    return summary, json_path, md_path
