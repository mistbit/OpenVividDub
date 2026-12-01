"""Transcript, translation, and aligned timeline schemas (Atoms 03, 04, 06)."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from open_vivid_dub.schemas.audio import SpeakerRef


class WordTimestamp(BaseModel):
    word: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_order(self) -> WordTimestamp:
        if self.end_sec < self.start_sec:
            raise ValueError("Word end_sec must be >= start_sec")
        return self


class Segment(BaseModel):
    """Single diarized utterance produced by Atom 03 (`transcribe`)."""

    segment_id: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    text: str
    speaker_id: str = "SPEAKER_00"
    language: str = "zh"
    emotion: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    words: list[WordTimestamp] = Field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Segment:
        if self.end_sec <= self.start_sec:
            raise ValueError("Segment end_sec must be > start_sec")
        return self


class TranscriptDoc(BaseModel):
    """Output contract of Atom 03 (`transcribe`)."""

    schema_version: str = "1.0"
    provider: str
    source_audio_path: str
    language: str = "zh"
    duration_sec: float = Field(ge=0)
    segments: list[Segment] = Field(default_factory=list)
    speaker_refs: list[SpeakerRef] = Field(default_factory=list)
    elapsed_sec: float = Field(ge=0)


class TranslatedSegment(BaseModel):
    """Single duration-aware translated utterance produced by Atom 04 (`translate`)."""

    segment_id: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    speaker_id: str = "SPEAKER_00"
    source_text: str
    translated_text: str
    emotion: str | None = None
    target_duration_sec: float = Field(gt=0)
    estimated_cps: float | None = Field(default=None, ge=0)
    estimated_speed_ratio: float | None = Field(default=None, ge=0)
    rewrite_rounds: int = Field(default=0, ge=0)


class TranslatedDoc(BaseModel):
    """Output contract of Atom 04 (`translate`)."""

    schema_version: str = "1.0"
    provider: str
    model: str
    source_lang: str = "zh"
    target_lang: str = "en"
    glossary: dict[str, str] = Field(default_factory=dict)
    segments: list[TranslatedSegment] = Field(default_factory=list)
    elapsed_sec: float = Field(ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)


class AlignedSegment(BaseModel):
    """Final time-aligned segment after mixing, ready for SRT/ASS rendering."""

    segment_id: str
    speaker_id: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    source_text: str
    translated_text: str
    applied_speed_ratio: float = Field(default=1.0, gt=0)


class AlignedDoc(BaseModel):
    """Final subtitle timeline produced by Atom 06 (`mix`) for Atom 08 (`render`)."""

    schema_version: str = "1.0"
    source_lang: str = "zh"
    target_lang: str = "en"
    segments: list[AlignedSegment] = Field(default_factory=list)
