"""YouTube Studio validation for long-form videos and custom thumbnails."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from open_vivid_dub.schemas.media import MediaInfo
from open_vivid_dub.schemas.publish import PublishCheck, PublishMetadata

# YouTube Studio upload Help and custom thumbnail Help (not API payload limits).
_MAX_VIDEO_SIZE = 256_000_000_000
_MAX_VIDEO_DURATION = 12 * 60 * 60
_MAX_THUMBNAIL_SIZE = 50_000_000


def check_youtube(
    metadata: PublishMetadata, video: MediaInfo | None, thumbnail: MediaInfo | None
) -> Iterator[PublishCheck]:
    for name, text, limit in (
        ("title", metadata.title, 100),
        ("description", metadata.description, 5000),
    ):
        if len(text) > limit or any(char in text for char in "<>"):
            yield PublishCheck(
                severity="error",
                code=f"youtube.{name}",
                message=f"YouTube {name} must fit {limit} characters and not contain < or >.",
            )
    if "\n" in metadata.title or "\r" in metadata.title:
        yield PublishCheck(
            severity="error", code="youtube.title_lines", message="Use a single-line title."
        )
    if not metadata.description:
        yield PublishCheck(
            severity="warning",
            code="youtube.description_missing",
            message="Consider adding a description for viewers.",
        )

    for field, message in (
        ("made_for_kids", "Confirm the Made for Kids setting in YouTube Studio."),
        ("contains_synthetic_media", "Decide whether to disclose altered/synthetic content."),
    ):
        if getattr(metadata, field) is None:
            yield PublishCheck(severity="review", code=f"youtube.{field}", message=message)

    if video is not None and video.video is not None:
        if video.file_size_bytes > _MAX_VIDEO_SIZE or video.duration_sec > _MAX_VIDEO_DURATION:
            yield PublishCheck(
                severity="error",
                code="youtube.video_limit",
                message="YouTube Studio accepts videos up to 256 GB and 12 hours.",
            )
        if video.duration_sec > 15 * 60:
            yield PublishCheck(
                severity="warning",
                code="youtube.long_video",
                message="Verify your YouTube channel before uploading videos over 15 minutes.",
            )
        if (
            Path(video.media_path).suffix.lower() != ".mp4"
            or "mp4" not in video.container_format.split(",")
            or video.video.codec != "h264"
        ):
            yield PublishCheck(
                severity="warning",
                code="youtube.video_encoding",
                message="MP4 with H.264 is recommended; the video will be copied as-is.",
            )
        if video.audio and (video.audio.codec != "aac" or video.audio.sample_rate != 48000):
            yield PublishCheck(
                severity="warning",
                code="youtube.audio_encoding",
                message="AAC at 48 kHz is recommended; the existing audio will be copied as-is.",
            )

    if thumbnail is None:
        return
    image = thumbnail.video
    suffix = Path(thumbnail.media_path).suffix.lower()
    expected = {".jpg": "mjpeg", ".jpeg": "mjpeg", ".png": "png"}.get(suffix)
    if not image or expected is None or image.codec != expected:
        yield PublishCheck(
            severity="error",
            code="youtube.thumbnail_format",
            message="Supply a JPEG or PNG thumbnail with a matching file extension.",
        )
        return
    if thumbnail.file_size_bytes >= _MAX_THUMBNAIL_SIZE:
        yield PublishCheck(
            severity="error",
            code="youtube.thumbnail_limit",
            message="Supply a thumbnail smaller than 50 MB.",
        )
    if image.width < 640 or abs(image.width / image.height - 16 / 9) > 0.02:
        yield PublishCheck(
            severity="warning",
            code="youtube.thumbnail_dimensions",
            message="For long-form videos use a 16:9 thumbnail, at least 640 px wide.",
        )
