"""Platform-agnostic schemas for remote video sniffing and downloading (`fetch`)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from open_vivid_dub.schemas.media import MediaInfo

FetchAuthState = Literal["guest", "logged_in", "vip"]


class VideoPartInfo(BaseModel):
    """Metadata for one part/episode within a multi-part remote video."""

    part_number: int = Field(ge=1)
    part_id: str
    title: str
    duration_sec: float = Field(default=0.0, ge=0)
    width: int | None = None
    height: int | None = None


class RemoteVideoStream(BaseModel):
    """One video stream candidate returned by a video platform."""

    quality_id: int
    quality_label: str
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    fps: float = Field(default=0.0, ge=0)
    codec_id: int | None = None
    codec: str
    codecs_raw: str
    bandwidth_bps: int = Field(default=0, ge=0)
    container: str = "mp4"
    urls: list[str] = Field(default_factory=list)


class RemoteAudioStream(BaseModel):
    """One audio stream candidate returned by a video platform."""

    audio_id: str
    quality_label: str
    codec: str = "aac"
    codecs_raw: str = ""
    bandwidth_bps: int = Field(default=0, ge=0)
    urls: list[str] = Field(default_factory=list)


class VideoSniffResult(BaseModel):
    """Output contract of `sniff_video` (metadata + unlocked streams)."""

    schema_version: str = "1.0"
    platform: str
    provider: str
    source_input: str
    resolved_url: str
    video_id: str
    secondary_id: str | None = None
    part_id: str = ""
    part_number: int = Field(default=1, ge=1)
    part_title: str = ""
    title: str
    description: str = ""
    uploader: str = ""
    uploader_id: str | None = None
    duration_sec: float = Field(default=0.0, ge=0)
    cover_url: str | None = None
    requires_fallback_backend: bool = False
    redirect_url: str | None = None
    auth_state: FetchAuthState = "guest"
    auth_source: str = "guest"
    auth_warning: str | None = None
    parts: list[VideoPartInfo] = Field(default_factory=list)
    accept_qualities: list[int] = Field(default_factory=list)
    accept_descriptions: list[str] = Field(default_factory=list)
    returned_qualities: list[int] = Field(default_factory=list)
    video_streams: list[RemoteVideoStream] = Field(default_factory=list)
    audio_streams: list[RemoteAudioStream] = Field(default_factory=list)
    progressive_urls: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    elapsed_sec: float = Field(default=0.0, ge=0)


class FetchResult(BaseModel):
    """Output contract of `download_video`."""

    schema_version: str = "1.0"
    platform: str
    provider: str
    source_input: str
    resolved_url: str
    video_id: str
    part_id: str = ""
    part_number: int = Field(default=1, ge=1)
    title: str
    auth_state: FetchAuthState = "guest"
    auth_source: str = "guest"
    auth_warning: str | None = None
    requested_quality: str
    selected_quality_id: int | None = None
    selected_quality_label: str = ""
    selected_video_codec: str | None = None
    selected_audio_codec: str | None = None
    quality_degraded: bool = False
    degrade_reason: str | None = None
    audio_only: bool = False
    output_path: str
    cover_path: str | None = None
    subtitle_paths: list[str] = Field(default_factory=list)
    file_size_bytes: int = Field(default=0, ge=0)
    media_info: MediaInfo | None = None
    sniff_result: VideoSniffResult | None = None
    elapsed_sec: float = Field(default=0.0, ge=0)
