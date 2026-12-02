"""Platform-agnostic remote video sniffing, downloading & verification (`fetch`)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from open_vivid_dub.providers.base import BaseVideoFetcher
from open_vivid_dub.providers.fetch_common import safe_probe_media
from open_vivid_dub.providers.fetchers import resolve_fetcher
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    FetchResult,
    MetricItem,
    VideoSniffResult,
)


def sniff_video(
    source: str,
    *,
    provider: str | None = None,
    part: int | None = None,
    cookies_file: Path | None = None,
    cookie_string: str | None = None,
    cookies_from_browser: str | None = "auto",
    strict_auth: bool = False,
    proxy: str | None = None,
    output_dir: Path | None = None,
    fetcher_instance: BaseVideoFetcher | None = None,
) -> VideoSniffResult:
    """Sniff remote video metadata, multi-part info, auth state, and available streams."""
    fetcher = fetcher_instance or resolve_fetcher(source, provider=provider)
    return fetcher.sniff(
        source,
        part=part,
        cookies_file=cookies_file,
        cookie_string=cookie_string,
        cookies_from_browser=cookies_from_browser,
        strict_auth=strict_auth,
        proxy=proxy,
        output_dir=output_dir,
    )


def download_video(
    source: str,
    output_dir: Path,
    *,
    provider: str | None = None,
    quality: str | int = "best",
    codec: Literal["auto", "avc", "hevc", "av1"] = "auto",
    part: int | None = None,
    audio_only: bool = False,
    download_cover: bool = False,
    download_subtitles: bool = False,
    filename_stem: str | None = None,
    cookies_file: Path | None = None,
    cookie_string: str | None = None,
    cookies_from_browser: str | None = "auto",
    strict_auth: bool = False,
    backend: Literal["auto", "native", "yt_dlp"] = "auto",
    proxy: str | None = None,
    fetcher_instance: BaseVideoFetcher | None = None,
) -> FetchResult:
    """Sniff and download a remote video (or audio-only track) via registered site fetchers."""
    fetcher = fetcher_instance or resolve_fetcher(source, provider=provider)
    return fetcher.download(
        source,
        output_dir,
        quality=quality,
        codec=codec,
        part=part,
        audio_only=audio_only,
        download_cover=download_cover,
        download_subtitles=download_subtitles,
        filename_stem=filename_stem,
        cookies_file=cookies_file,
        cookie_string=cookie_string,
        cookies_from_browser=cookies_from_browser,
        strict_auth=strict_auth,
        backend=backend,
        proxy=proxy,
    )


def verify_fetch(
    result: FetchResult | Path,
    *,
    case_id: str = "ad_hoc",
    max_av_drift_ms: float = 250.0,
    allow_degraded: bool = True,
) -> AtomEvalResult:
    """Deterministic verification of fetched remote media file & stream integrity."""
    res = (
        FetchResult.model_validate_json(result.read_text(encoding="utf-8"))
        if isinstance(result, Path)
        else result
    )
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    out_path = Path(res.output_path)
    present = out_path.exists() and out_path.stat().st_size > 0
    metrics.append(
        MetricItem(
            name="output_file_present",
            value=present,
            threshold="True",
            status=CheckStatus.PASS if present else CheckStatus.FAIL,
        )
    )
    if not present:
        anomalies.append(
            AnomalyItem(
                case_id=case_id,
                atom="fetch",
                location="output_path",
                reason="Fetched media file is missing or empty.",
                severity=CheckStatus.FAIL,
            )
        )
        return AtomEvalResult(
            atom="fetch",
            provider=res.provider,
            status=CheckStatus.FAIL,
            metrics=metrics,
            anomalies=anomalies,
            elapsed_sec=res.elapsed_sec,
        )

    info = res.media_info or safe_probe_media(out_path, source_uri=res.resolved_url)
    if info is None:
        anomalies.append(
            AnomalyItem(
                case_id=case_id,
                atom="fetch",
                location="ffprobe",
                reason="ffprobe could not inspect the fetched media file.",
                severity=CheckStatus.FAIL,
                artifact_path=str(out_path),
            )
        )
        return AtomEvalResult(
            atom="fetch",
            provider=res.provider,
            status=CheckStatus.FAIL,
            metrics=metrics,
            anomalies=anomalies,
            elapsed_sec=res.elapsed_sec,
        )

    has_audio = info.audio is not None
    metrics.append(
        MetricItem(
            name="audio_stream_present",
            value=has_audio,
            threshold="True",
            status=CheckStatus.PASS if has_audio else CheckStatus.WARN,
        )
    )

    if not res.audio_only:
        has_video = info.video is not None
        metrics.append(
            MetricItem(
                name="video_stream_present",
                value=has_video,
                threshold="True",
                status=CheckStatus.PASS if has_video else CheckStatus.FAIL,
            )
        )
        if info.video is not None:
            v = info.video
            metrics.append(
                MetricItem(
                    name="video_resolution",
                    value=f"{v.width}x{v.height} ({v.codec}, {v.fps:.2f}fps)",
                    status=CheckStatus.PASS,
                )
            )
            if info.audio is not None:
                drift_ms = round(abs(v.duration_sec - info.audio.duration_sec) * 1000.0, 2)
                drift_ok = drift_ms <= max_av_drift_ms
                drift_warn = drift_ms <= max(600.0, max_av_drift_ms * 2)
                drift_status = (
                    CheckStatus.PASS
                    if drift_ok
                    else (CheckStatus.WARN if drift_warn else CheckStatus.FAIL)
                )
                metrics.append(
                    MetricItem(
                        name="av_duration_drift_ms",
                        value=drift_ms,
                        unit="ms",
                        threshold=f"<= {max_av_drift_ms} ms",
                        higher_is_better=False,
                        status=drift_status,
                    )
                )

    if res.sniff_result and res.sniff_result.duration_sec > 0:
        dur_diff = round(abs(info.duration_sec - res.sniff_result.duration_sec), 2)
        dur_ok = dur_diff <= 2.5
        metrics.append(
            MetricItem(
                name="duration_diff_sec",
                value=dur_diff,
                unit="s",
                threshold="<= 2.5 s",
                higher_is_better=False,
                status=CheckStatus.PASS if dur_ok else CheckStatus.WARN,
            )
        )

    q_status = CheckStatus.PASS
    if res.quality_degraded:
        q_status = CheckStatus.WARN if allow_degraded else CheckStatus.FAIL
        anomalies.append(
            AnomalyItem(
                case_id=case_id,
                atom="fetch",
                location="quality",
                reason=res.degrade_reason or "Quality degraded below requested target.",
                severity=q_status,
                artifact_path=str(out_path),
            )
        )
    metrics.append(
        MetricItem(
            name="quality_unlocked",
            value=res.selected_quality_label or res.requested_quality,
            threshold=res.requested_quality,
            status=q_status,
            note=res.degrade_reason or "",
        )
    )

    statuses = [m.status for m in metrics]
    if CheckStatus.FAIL in statuses:
        overall = CheckStatus.FAIL
    elif CheckStatus.WARN in statuses:
        overall = CheckStatus.WARN
    else:
        overall = CheckStatus.PASS

    return AtomEvalResult(
        atom="fetch",
        provider=res.provider,
        status=overall,
        used_ground_truth=False,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=res.elapsed_sec,
    )
