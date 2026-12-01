"""Atom 08 (`render`) evaluator: output stream integrity, A/V sync, and ASS/SRT hygiene."""

from __future__ import annotations

import re
from pathlib import Path

from open_vivid_dub.atoms.ingest import probe_media
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    MetricItem,
    RenderResult,
)

_ASS_TIME_RE = re.compile(
    r"^Dialogue:\s*\d+,(\d+:\d{2}:\d{2}\.\d{2}),(\d+:\d{2}:\d{2}\.\d{2}),[^,]*,[^,]*,[^,]*,[^,]*,[^,]*,[^,]*,(.*)$"
)


def _ass_to_sec(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def inspect_ass_file(ass_path: Path, *, max_lines: int = 2) -> dict[str, int | float]:
    """Validate ASS dialogue cues for timeline overlap, excessive line count, and peak CPS."""
    cues: list[tuple[float, float, str]] = []
    for ln in ass_path.read_text(encoding="utf-8").splitlines():
        m = _ASS_TIME_RE.match(ln.strip())
        if m:
            cues.append((_ass_to_sec(m.group(1)), _ass_to_sec(m.group(2)), m.group(3)))

    cues.sort(key=lambda c: c[0])
    overlaps = 0
    over_line_limit = 0
    max_cps = 0.0
    for idx, (s, e, text) in enumerate(cues):
        if idx > 0 and s < cues[idx - 1][1] - 0.02:
            overlaps += 1
        plain_lines = re.sub(r"\{[^}]*\}", "", text).split(r"\N")
        if len(plain_lines) > max_lines:
            over_line_limit += 1
        plain = "".join(plain_lines).strip()
        dur = max(0.25, e - s)
        max_cps = max(max_cps, len(plain) / dur)

    return {
        "cue_count": len(cues),
        "overlap_count": overlaps,
        "over_line_limit_count": over_line_limit,
        "max_cps": round(max_cps, 2),
    }


def evaluate_render(
    result: RenderResult,
    *,
    case_id: str = "ad_hoc",
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_av_drift_ms: float = 50.0,
    max_lines: int = 2,
) -> AtomEvalResult:
    """Evaluate Atom 08 final rendered video stream compliance & subtitle typography hygiene."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    out_p = Path(result.output_video_path)
    if not out_p.exists() or out_p.stat().st_size == 0:
        return AtomEvalResult(
            atom="render",
            provider="ffmpeg+libass",
            status=CheckStatus.FAIL,
            metrics=[MetricItem(name="output_video_present", value=False, status=CheckStatus.FAIL)],
            elapsed_sec=result.elapsed_sec,
        )

    info = probe_media(out_p)
    v = info.video
    a = info.audio
    streams_ok = v is not None and a is not None
    metrics.append(
        MetricItem(
            name="av_streams_present",
            value=streams_ok,
            threshold="True",
            status=CheckStatus.PASS if streams_ok else CheckStatus.FAIL,
        )
    )
    if v is not None and a is not None:
        if expected_width is not None and expected_height is not None:
            res_ok = v.width == expected_width and v.height == expected_height
            metrics.append(
                MetricItem(
                    name="resolution_matches_source",
                    value=f"{v.width}x{v.height}",
                    threshold=f"{expected_width}x{expected_height}",
                    status=CheckStatus.PASS if res_ok else CheckStatus.FAIL,
                )
            )
        drift_ms = round(abs(v.duration_sec - a.duration_sec) * 1000.0, 2)
        metrics.append(
            MetricItem(
                name="av_duration_drift_ms",
                value=drift_ms,
                unit="ms",
                threshold=f"<= {max_av_drift_ms} ms",
                higher_is_better=False,
                status=CheckStatus.PASS if drift_ms <= max_av_drift_ms else CheckStatus.WARN,
            )
        )

    if result.ass_path and Path(result.ass_path).exists():
        stats = inspect_ass_file(Path(result.ass_path), max_lines=max_lines)
        metrics.extend(
            [
                MetricItem(
                    name="subtitle_cue_overlaps",
                    value=stats["overlap_count"],
                    threshold="== 0",
                    higher_is_better=False,
                    status=CheckStatus.PASS if stats["overlap_count"] == 0 else CheckStatus.FAIL,
                ),
                MetricItem(
                    name="subtitle_over_max_lines",
                    value=stats["over_line_limit_count"],
                    threshold=f"<= {max_lines} lines (0 violations)",
                    higher_is_better=False,
                    status=(
                        CheckStatus.PASS
                        if stats["over_line_limit_count"] == 0
                        else CheckStatus.WARN
                    ),
                ),
            ]
        )
        if stats["overlap_count"] > 0:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="render",
                    location="ass_timeline",
                    reason=f"Found {stats['overlap_count']} overlapping subtitle cues.",
                    severity=CheckStatus.FAIL,
                    artifact_path=result.ass_path,
                )
            )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="render",
        provider="ffmpeg+libass",
        status=overall,
        used_ground_truth=False,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=result.elapsed_sec,
    )
