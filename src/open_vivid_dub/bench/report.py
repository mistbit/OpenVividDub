"""Markdown + JSON benchmark report renderer with baseline regression diffs."""

from __future__ import annotations

from pathlib import Path

from open_vivid_dub.schemas import BenchmarkRunSummary, CheckStatus, MetricItem

_STATUS_BADGE = {
    CheckStatus.PASS: "PASS",
    CheckStatus.WARN: "WARN",
    CheckStatus.FAIL: "FAIL",
    CheckStatus.SKIP: "SKIP",
}


def _index_numeric_metrics(summary: BenchmarkRunSummary) -> dict[tuple[str, str, str], MetricItem]:
    indexed: dict[tuple[str, str, str], MetricItem] = {}
    for case in summary.cases:
        for atom_res in case.atom_results:
            for metric in atom_res.metrics:
                if isinstance(metric.value, (int, float)) and not isinstance(metric.value, bool):
                    indexed[(case.case_id, atom_res.atom, metric.name)] = metric
    return indexed


def _format_delta(cur: MetricItem, prev: MetricItem | None) -> str:
    if prev is None:
        return "—"
    if not (
        isinstance(cur.value, (int, float))
        and isinstance(prev.value, (int, float))
        and not isinstance(cur.value, bool)
        and not isinstance(prev.value, bool)
    ):
        return "—"
    delta = float(cur.value) - float(prev.value)
    if abs(delta) < 1e-6:
        return "0"
    sign = "+" if delta > 0 else ""
    if cur.higher_is_better is True:
        marker = "▲" if delta > 0 else "▼"
    elif cur.higher_is_better is False:
        marker = "▲" if delta < 0 else "▼"
    else:
        marker = "•"
    return f"{marker} {sign}{delta:.3g}{cur.unit}"


def render_markdown_report(
    summary: BenchmarkRunSummary,
    *,
    baseline: BenchmarkRunSummary | None = None,
) -> str:
    """Render a structured Markdown evaluation report with optional baseline diff."""
    lines: list[str] = [
        f"# OpenVividDub Benchmark Report (`{summary.run_id}`)",
        "",
        "## 1. Run Overview",
        "",
        f"- **Overall Status**: `{_STATUS_BADGE[summary.overall_status]}`",
        f"- **Timestamp**: `{summary.timestamp_iso}`",
        f"- **Git Commit**: `{summary.git_sha}`",
        f"- **Cases Executed**: {len(summary.cases)}",
        f"- **Total Elapsed**: {summary.total_elapsed_sec:.2f}s",
        f"- **Estimated API Cost**: ¥{summary.total_cost_cny:.4f}",
    ]
    if baseline is not None:
        lines.append(f"- **Baseline Compared**: `{baseline.run_id}` (`{baseline.git_sha}`)")
    if summary.providers:
        provider_str = ", ".join(f"`{k}={v}`" for k, v in sorted(summary.providers.items()))
        lines.append(f"- **Providers**: {provider_str}")

    lines.extend(["", "## 2. Case Summary", ""])
    lines.append("| Case ID | Category | Status | Atoms | Elapsed (s) | Cost (CNY) |")
    lines.append("| :--- | :--- | :---: | :--- | ---: | ---: |")
    for case in summary.cases:
        atoms_str = ", ".join(f"{a.atom}:{a.status.value}" for a in case.atom_results) or "—"
        lines.append(
            f"| `{case.case_id}` | {case.category} | `{case.status.value}` | "
            f"{atoms_str} | {case.total_elapsed_sec:.2f} | ¥{case.total_cost_cny:.4f} |"
        )

    baseline_metrics = _index_numeric_metrics(baseline) if baseline else {}

    lines.extend(["", "## 3. Atomic Metrics & Regression Diff", ""])
    lines.append("| Case ID | Atom | Provider | GT | Metric | Value | Threshold | Status | Delta |")
    lines.append("| :--- | :--- | :--- | :---: | :--- | ---: | :--- | :---: | :--- |")
    for case in summary.cases:
        for atom_res in case.atom_results:
            gt_flag = "Yes" if atom_res.used_ground_truth else "No"
            for m in atom_res.metrics:
                prev = baseline_metrics.get((case.case_id, atom_res.atom, m.name))
                val_str = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
                lines.append(
                    f"| `{case.case_id}` | `{atom_res.atom}` | `{atom_res.provider}` | "
                    f"{gt_flag} | `{m.name}` | {val_str} | {m.threshold or '—'} | "
                    f"`{m.status.value}` | {_format_delta(m, prev)} |"
                )

    lines.extend(["", "## 4. Top Anomalies", ""])
    if not summary.top_anomalies:
        lines.append("No anomalies detected.")
    else:
        lines.append("| Severity | Case ID | Atom | Location | Reason | Artifact |")
        lines.append("| :---: | :--- | :--- | :--- | :--- | :--- |")
        for item in summary.top_anomalies[:10]:
            art = f"`{item.artifact_path}`" if item.artifact_path else "—"
            lines.append(
                f"| `{item.severity.value}` | `{item.case_id}` | `{item.atom}` | "
                f"`{item.location}` | {item.reason} | {art} |"
            )

    lines.append("")
    return "\n".join(lines)


def save_report(
    summary: BenchmarkRunSummary,
    report_dir: Path,
    *,
    baseline: BenchmarkRunSummary | None = None,
) -> tuple[Path, Path]:
    """Write `summary.json` and `report.md` into `report_dir`."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "summary.json"
    md_path = report_dir / "report.md"

    json_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary, baseline=baseline), encoding="utf-8")
    return json_path, md_path
