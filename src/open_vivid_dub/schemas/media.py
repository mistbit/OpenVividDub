"""Media metadata and Atom 01 (ingest) schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class VideoStreamInfo(BaseModel):
    codec: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    duration_sec: float = Field(ge=0)
    bitrate_bps: int | None = None
    pix_fmt: str | None = None

    @property
    def aspect_ratio_label(self) -> str:
        ratio = self.width / self.height
        if abs(ratio - 16 / 9) < 0.08:
            return "16:9"
        if abs(ratio - 9 / 16) < 0.08:
            return "9:16"
        if abs(ratio - 1.0) < 0.05:
            return "1:1"
        return f"{self.width}:{self.height}"


class AudioStreamInfo(BaseModel):
    codec: str
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    duration_sec: float = Field(ge=0)
    bitrate_bps: int | None = None


class MediaInfo(BaseModel):
    source_uri: str
    media_path: str
    container_format: str
    duration_sec: float = Field(ge=0)
    file_size_bytes: int = Field(ge=0)
    video: VideoStreamInfo | None = None
    audio: AudioStreamInfo | None = None


class IngestResult(BaseModel):
    """Output contract of Atom 01 (`ingest`)."""

    schema_version: str = "1.0"
    source_uri: str
    video_path: str
    audio_48k_path: str
    audio_16k_mono_path: str
    media_info: MediaInfo
    elapsed_sec: float = Field(ge=0)
