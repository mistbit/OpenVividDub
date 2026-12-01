"""Audio separation, dubbing, and mixing schemas (Atoms 02, 05, 06)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SeparateResult(BaseModel):
    """Output contract of Atom 02 (`separate`)."""

    schema_version: str = "1.0"
    provider: str
    input_audio_path: str
    vocals_path: str
    bgm_path: str
    sample_rate: int = Field(gt=0)
    duration_sec: float = Field(ge=0)
    elapsed_sec: float = Field(ge=0)


class SpeakerRef(BaseModel):
    """Clean reference clip extracted per speaker for zero-shot voice cloning."""

    speaker_id: str
    audio_path: str
    duration_sec: float = Field(gt=0)
    source_segment_ids: list[str] = Field(default_factory=list)
    estimated_snr_db: float | None = None
    reference_text: str | None = None


class DubSegment(BaseModel):
    """Synthesized speech audio for one translated segment."""

    segment_id: str
    speaker_id: str
    text: str
    target_start_sec: float = Field(ge=0)
    target_end_sec: float = Field(gt=0)
    audio_path: str
    actual_duration_sec: float = Field(gt=0)
    sample_rate: int = Field(gt=0)
    provider: str
    retry_count: int = Field(default=0, ge=0)
    roundtrip_wer: float | None = None
    speaker_sim: float | None = None


class DubManifest(BaseModel):
    """Output contract of Atom 05 (`dub`)."""

    schema_version: str = "1.0"
    provider: str
    target_lang: str
    segments: list[DubSegment] = Field(default_factory=list)
    elapsed_sec: float = Field(ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)


class MixResult(BaseModel):
    """Output contract of Atom 06 (`mix`)."""

    schema_version: str = "1.0"
    dubbed_audio_path: str
    aligned_doc_path: str
    duration_sec: float = Field(ge=0)
    integrated_lufs: float | None = None
    true_peak_dbtp: float | None = None
    max_speed_ratio: float = Field(default=1.0, gt=0)
    segments_over_speed_limit: int = Field(default=0, ge=0)
    overlap_count: int = Field(default=0, ge=0)
    elapsed_sec: float = Field(ge=0)
