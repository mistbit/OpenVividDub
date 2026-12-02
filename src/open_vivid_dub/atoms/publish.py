"""Prepare a portable, preflighted publishing package without uploading anything."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

from open_vivid_dub.atoms.ingest import probe_media
from open_vivid_dub.publishers.youtube import check_youtube
from open_vivid_dub.schemas.media import MediaInfo
from open_vivid_dub.schemas.publish import (
    PublishCheck,
    PublishManifest,
    PublishMetadata,
    PublishSubtitle,
)

PlatformCheck = Callable[
    [PublishMetadata, MediaInfo | None, MediaInfo | None], Iterable[PublishCheck]
]
_PLATFORM_CHECKS: dict[str, PlatformCheck] = {"youtube": check_youtube}
PUBLISH_PLATFORMS = tuple(_PLATFORM_CHECKS)
MANIFEST_FILENAME = "publish_manifest.json"

_SRT_TIME = r"[0-9]{2,}:[0-5][0-9]:[0-5][0-9],[0-9]{3}"
_SRT_RANGE = re.compile(rf"({_SRT_TIME})\s+-->\s+({_SRT_TIME})")


class PublishPreflightError(ValueError):
    """Invalid input assets or metadata; no package was written."""

    def __init__(self, checks: list[PublishCheck]) -> None:
        self.checks = checks
        super().__init__("; ".join(check.message for check in checks if check.severity == "error"))


def _timestamp_ms(timestamp: str) -> int:
    hours, minutes, seconds, milliseconds = map(int, re.split("[:,]", timestamp))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + milliseconds


def _check_srt(path: Path, duration_sec: float | None) -> Iterable[PublishCheck]:
    try:
        if path.suffix.lower() != ".srt" or not path.is_file():
            raise ValueError(f"Use an existing local SRT file: {path}")
        content = path.read_text(encoding="utf-8-sig").strip()
        if not content:
            raise ValueError("Subtitle file has no cues.")
        last_start = -1
        latest_end = 0
        overlap_count = 0
        for number, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", content), 1):
            lines = block.splitlines()
            match = _SRT_RANGE.fullmatch(lines[1].strip()) if len(lines) >= 3 else None
            if not match or not lines[0].strip().isdecimal() or not any(lines[2:]):
                raise ValueError(f"Cue {number} must have an index, SRT timestamps, and text.")
            start, end = map(_timestamp_ms, match.groups())
            if end <= start or start < last_start:
                raise ValueError(f"Cue {number} has a nonpositive duration or is out of order.")
            if duration_sec is not None and end > round(duration_sec * 1000) + 100:
                raise ValueError(f"Cue {number} ends after the video.")
            overlap_count += start < latest_end
            last_start, latest_end = start, max(latest_end, end)
        if overlap_count:
            yield PublishCheck(
                severity="warning",
                code="subtitle.overlap",
                message=f"{overlap_count} subtitle cue(s) overlap a previous cue.",
            )
    except UnicodeError:
        yield PublishCheck(
            severity="error", code="subtitle.invalid", message="Encode the SRT file as UTF-8."
        )
    except (OSError, ValueError) as exc:
        yield PublishCheck(severity="error", code="subtitle.invalid", message=str(exc))


def _probe(path: Path, asset: str, checks: list[PublishCheck]) -> MediaInfo | None:
    try:
        if not path.is_file():
            raise ValueError(f"Not a local file: {path}")
        # Validate the supplied suffix, which determines the copied asset's filename.
        return probe_media(path, local_only=True).model_copy(update={"media_path": str(path)})
    except (OSError, RuntimeError, ValueError) as exc:
        checks.append(PublishCheck(severity="error", code=f"{asset}.probe", message=str(exc)))
        return None


def prepare_publish_package(
    platform: str,
    video_path: Path,
    output_dir: Path,
    *,
    metadata: PublishMetadata,
    subtitle_path: Path | None = None,
    subtitle_language: str | None = None,
    thumbnail_path: Path | None = None,
) -> PublishManifest:
    """Check and copy existing assets into a new output directory. Never uploads or transcodes."""
    if platform not in _PLATFORM_CHECKS:
        raise ValueError(
            f"Unsupported publishing platform {platform!r}: {', '.join(PUBLISH_PLATFORMS)}"
        )
    if (subtitle_path is None) != (subtitle_language is None):
        raise ValueError("Supply a language tag when and only when an SRT file is included.")

    video_name = f"video{video_path.suffix.lower()}"
    thumbnail_name = f"thumbnail{thumbnail_path.suffix.lower()}" if thumbnail_path else None
    subtitle = (
        PublishSubtitle(path="subtitles.srt", language=subtitle_language)
        if subtitle_language is not None
        else None
    )

    checks: list[PublishCheck] = []
    video = _probe(video_path, "video", checks)
    duration = None
    if video is not None:
        if video.video is not None:
            duration = video.video.duration_sec or video.duration_sec
        if not duration:
            checks.append(
                PublishCheck(
                    severity="error",
                    code="video.stream",
                    message="Supply a file with a video stream and a positive duration.",
                )
            )
        if video.audio is None:
            checks.append(
                PublishCheck(
                    severity="warning",
                    code="video.no_audio",
                    message="The video has no audio track.",
                )
            )
    thumbnail = _probe(thumbnail_path, "thumbnail", checks) if thumbnail_path else None
    if subtitle_path is not None:
        checks.extend(_check_srt(subtitle_path, duration or None))

    if metadata.rights_confirmed is not True:
        checks.append(
            PublishCheck(
                severity="error" if metadata.rights_confirmed is False else "review",
                code="rights.confirmation",
                message="Confirm video, music, image, and voice rights before publishing.",
            )
        )
    checks.extend(_PLATFORM_CHECKS[platform](metadata, video, thumbnail))
    if any(check.severity == "error" for check in checks):
        raise PublishPreflightError(checks)

    manifest = PublishManifest(
        platform=platform,
        metadata=metadata,
        video_path=video_name,
        title_path="title.txt",
        description_path="description.txt",
        thumbnail_path=thumbnail_name,
        subtitles=[subtitle] if subtitle is not None else [],
        checks=checks,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(video_path, output_dir / manifest.video_path)
    if thumbnail_path is not None and thumbnail_name is not None:
        shutil.copyfile(thumbnail_path, output_dir / thumbnail_name)
    if subtitle_path is not None and subtitle is not None:
        shutil.copyfile(subtitle_path, output_dir / subtitle.path)
    (output_dir / manifest.title_path).write_text(metadata.title + "\n", encoding="utf-8")
    (output_dir / manifest.description_path).write_text(
        metadata.description + "\n", encoding="utf-8"
    )
    # Write the manifest last; a failed copy cannot leave a seemingly complete package.
    (output_dir / MANIFEST_FILENAME).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest
