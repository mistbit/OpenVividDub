"""Atom 01 (`ingest`): Local video or URL acquisition, ffprobe inspection, and WAV extraction."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlparse

from open_vivid_dub.media_tools import resolve_ffmpeg, resolve_ffprobe
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    AudioStreamInfo,
    CheckStatus,
    IngestResult,
    MediaInfo,
    MetricItem,
    VideoStreamInfo,
)


def _is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _run_cmd(cmd: list[str], *, error_prefix: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or proc.stdout).strip()[-1000:]
        raise RuntimeError(f"{error_prefix} (exit {proc.returncode}): {stderr_tail}")
    return proc


def probe_media(
    media_path: Path, *, source_uri: str | None = None, local_only: bool = False
) -> MediaInfo:
    """Inspect a media file; restrict ffprobe to the file protocol when local_only is set."""
    resolved = media_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Media file not found: {resolved}")

    proc = _run_cmd(
        [
            resolve_ffprobe(),
            "-v",
            "quiet",
            *(["-protocol_whitelist", "file"] if local_only else []),
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ],
        error_prefix="ffprobe failed",
    )
    payload = json.loads(proc.stdout)
    fmt = payload.get("format", {})
    streams = payload.get("streams", [])

    container_duration = float(fmt.get("duration") or 0.0)
    video_info: VideoStreamInfo | None = None
    audio_info: AudioStreamInfo | None = None

    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video" and video_info is None:
            fps = _parse_fps(stream.get("avg_frame_rate")) or _parse_fps(stream.get("r_frame_rate"))
            if fps <= 0:
                fps = 25.0
            stream_dur = float(stream.get("duration") or container_duration or 0.0)
            bitrate_raw = stream.get("bit_rate")
            bitrate = int(bitrate_raw) if bitrate_raw and str(bitrate_raw).isdigit() else None
            video_info = VideoStreamInfo(
                codec=str(stream.get("codec_name") or "unknown"),
                width=int(stream["width"]),
                height=int(stream["height"]),
                fps=round(fps, 4),
                duration_sec=round(stream_dur, 4),
                bitrate_bps=bitrate,
                pix_fmt=stream.get("pix_fmt"),
            )
        elif codec_type == "audio" and audio_info is None:
            stream_dur = float(stream.get("duration") or container_duration or 0.0)
            bitrate_raw = stream.get("bit_rate")
            bitrate = int(bitrate_raw) if bitrate_raw and str(bitrate_raw).isdigit() else None
            audio_info = AudioStreamInfo(
                codec=str(stream.get("codec_name") or "unknown"),
                sample_rate=int(stream.get("sample_rate") or 48000),
                channels=int(stream.get("channels") or 2),
                duration_sec=round(stream_dur, 4),
                bitrate_bps=bitrate,
            )

    return MediaInfo(
        source_uri=source_uri or str(resolved),
        media_path=str(resolved),
        container_format=str(fmt.get("format_name") or resolved.suffix.lstrip(".")),
        duration_sec=round(container_duration, 4),
        file_size_bytes=resolved.stat().st_size,
        video=video_info,
        audio=audio_info,
    )


def _download_with_ytdlp(url: str, output_dir: Path) -> Path:
    """Download remote video via `yt-dlp` into `output_dir/source.<ext>`."""
    try:
        import yt_dlp  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run `uv sync` first.") from exc

    outtmpl = str(output_dir / "source.%(ext)s")
    ydl_opts = {
        "outtmpl": outtmpl,
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded = Path(ydl.prepare_filename(info))
        if not downloaded.exists():
            mp4_candidate = downloaded.with_suffix(".mp4")
            if mp4_candidate.exists():
                return mp4_candidate
            matches = sorted(output_dir.glob("source.*"))
            if matches:
                return matches[0]
            raise RuntimeError(f"yt-dlp completed but output file was not found in {output_dir}")
        return downloaded


def _extract_wav(
    input_media: Path,
    output_wav: Path,
    *,
    sample_rate: int,
    channels: int,
) -> None:
    _run_cmd(
        [
            resolve_ffmpeg(),
            "-y",
            "-v",
            "error",
            "-i",
            str(input_media),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_wav),
        ],
        error_prefix=f"FFmpeg WAV extraction ({sample_rate}Hz/{channels}ch) failed",
    )


def ingest(
    source: str | Path,
    output_dir: Path,
    *,
    copy_video: bool = False,
) -> IngestResult:
    """Acquire local video or URL, inspect streams, and extract 48k stereo + 16k mono WAVs.

    Args:
        source: Local path to a video file or a remote URL supported by `yt-dlp`.
        output_dir: Directory where ingest outputs and JSON manifests are saved.
        copy_video: When True and `source` is a local file, copy it into `output_dir`.
    """
    t0 = time.perf_counter()
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    source_str = str(source)
    local_candidate = Path(source).expanduser()
    if local_candidate.exists():
        src_path = local_candidate.resolve()
        if copy_video:
            video_path = out_dir / f"source{src_path.suffix}"
            if src_path != video_path:
                shutil.copy2(src_path, video_path)
        else:
            video_path = src_path
    else:
        from open_vivid_dub.atoms.fetch import download_video
        from open_vivid_dub.providers.fetchers import can_fetch_source

        if can_fetch_source(source_str):
            fetch_res = download_video(source_str, out_dir, filename_stem="source")
            video_path = Path(fetch_res.output_path)
        elif _is_url(source_str):
            video_path = _download_with_ytdlp(source_str, out_dir)
        else:
            raise FileNotFoundError(f"Input video not found: {local_candidate.resolve()}")

    media_info = probe_media(video_path, source_uri=source_str)
    if media_info.audio is None:
        raise ValueError(f"Input media has no audio stream: {video_path}")

    audio_48k = out_dir / "source_audio_48k.wav"
    audio_16k = out_dir / "source_audio_16k_mono.wav"
    _extract_wav(video_path, audio_48k, sample_rate=48000, channels=2)
    _extract_wav(video_path, audio_16k, sample_rate=16000, channels=1)

    elapsed = round(time.perf_counter() - t0, 3)
    result = IngestResult(
        source_uri=source_str,
        video_path=str(video_path),
        audio_48k_path=str(audio_48k),
        audio_16k_mono_path=str(audio_16k),
        media_info=media_info,
        elapsed_sec=elapsed,
    )

    (out_dir / "media_info.json").write_text(media_info.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "ingest_result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


def verify_ingest(
    result: IngestResult,
    *,
    case_id: str = "ad_hoc",
    max_av_drift_ms: float = 50.0,
    expect_video: bool = True,
) -> AtomEvalResult:
    """Deterministic verification of Atom 01 outputs (streams, WAV specs, A/V sync)."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []

    video_path = Path(result.video_path)
    wav_48k = Path(result.audio_48k_path)
    wav_16k = Path(result.audio_16k_mono_path)

    files_ok = all(p.exists() and p.stat().st_size > 0 for p in (video_path, wav_48k, wav_16k))
    metrics.append(
        MetricItem(
            name="files_present",
            value=files_ok,
            threshold="True",
            status=CheckStatus.PASS if files_ok else CheckStatus.FAIL,
        )
    )
    if not files_ok:
        anomalies.append(
            AnomalyItem(
                case_id=case_id,
                atom="ingest",
                location="output_files",
                reason="One or more expected ingest output files are missing or empty.",
                severity=CheckStatus.FAIL,
            )
        )
        return AtomEvalResult(
            atom="ingest",
            provider="ffmpeg+ffprobe",
            status=CheckStatus.FAIL,
            metrics=metrics,
            anomalies=anomalies,
            elapsed_sec=result.elapsed_sec,
        )

    info_48k = probe_media(wav_48k)
    info_16k = probe_media(wav_16k)

    spec_48k_ok = (
        info_48k.audio is not None
        and info_48k.audio.sample_rate == 48000
        and info_48k.audio.channels == 2
    )
    spec_16k_ok = (
        info_16k.audio is not None
        and info_16k.audio.sample_rate == 16000
        and info_16k.audio.channels == 1
    )
    metrics.append(
        MetricItem(
            name="wav_48k_stereo_valid",
            value=spec_48k_ok,
            threshold="48000Hz / 2ch",
            status=CheckStatus.PASS if spec_48k_ok else CheckStatus.FAIL,
        )
    )
    metrics.append(
        MetricItem(
            name="wav_16k_mono_valid",
            value=spec_16k_ok,
            threshold="16000Hz / 1ch",
            status=CheckStatus.PASS if spec_16k_ok else CheckStatus.FAIL,
        )
    )

    if result.media_info.video is not None:
        v = result.media_info.video
        metrics.append(
            MetricItem(
                name="video_resolution",
                value=f"{v.width}x{v.height} ({v.aspect_ratio_label}, {v.fps:.2f}fps)",
                status=CheckStatus.PASS,
            )
        )
        drift_ms = round(abs(v.duration_sec - info_48k.duration_sec) * 1000.0, 2)
        src_audio_dur = (
            result.media_info.audio.duration_sec
            if result.media_info.audio is not None
            else v.duration_sec
        )
        extract_drift_ms = round(abs(src_audio_dur - info_48k.duration_sec) * 1000.0, 2)
        container_av_diff_ms = round(abs(v.duration_sec - src_audio_dur) * 1000.0, 2)
        is_container_padding = (
            drift_ms > max_av_drift_ms
            and drift_ms <= 500.0
            and extract_drift_ms <= max(max_av_drift_ms * 4.0, 200.0)
            and (container_av_diff_ms > 5.0 or info_48k.duration_sec >= v.duration_sec)
        )
        drift_ok = drift_ms <= max_av_drift_ms
        if drift_ok:
            drift_status = CheckStatus.PASS
        elif drift_ms <= max_av_drift_ms * 3 or is_container_padding:
            drift_status = CheckStatus.WARN
        else:
            drift_status = CheckStatus.FAIL
        drift_note = (
            f"Source MP4 audio padding/edit-list offset (container diff {container_av_diff_ms} ms)"
            if is_container_padding and not drift_ok
            else ""
        )
        metrics.append(
            MetricItem(
                name="av_duration_drift_ms",
                value=drift_ms,
                unit="ms",
                threshold=f"<= {max_av_drift_ms} ms",
                higher_is_better=False,
                status=drift_status,
                note=drift_note,
            )
        )
        if drift_status != CheckStatus.PASS:
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="ingest",
                    location="av_sync",
                    reason=(
                        f"A/V duration drift {drift_ms} ms exceeds threshold {max_av_drift_ms} ms"
                        + (f" ({drift_note})" if drift_note else "")
                    ),
                    severity=drift_status,
                    artifact_path=str(video_path),
                )
            )
    else:
        metrics.append(
            MetricItem(
                name="video_stream_present",
                value=False,
                threshold="True" if expect_video else "optional (audio-only)",
                status=CheckStatus.WARN if expect_video else CheckStatus.PASS,
                note="Audio-only input ingested.",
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
        atom="ingest",
        provider="ffmpeg+ffprobe",
        status=overall,
        used_ground_truth=False,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=result.elapsed_sec,
    )
