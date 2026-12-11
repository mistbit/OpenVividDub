"""Pydantic API models for OpenVividDub Studio backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from open_vivid_dub.lang import validate_supported_lang
from open_vivid_dub.pipeline import SolutionMode, StageId, StageStatus
from open_vivid_dub.schemas import SubtitleStyle

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
JobKind = Literal[
    "run_pipeline",
    "fetch_and_run",
    "retranslate",
    "redub_segments",
    "remix_and_render",
    "rerender",
]


class ProjectConfig(BaseModel):
    """Per-project localization configuration persisted in `project.json`."""

    solution: SolutionMode = "full"
    source_lang: Literal["zh", "en"] = "zh"
    target_lang: Literal["zh", "en"] = "en"
    category: Literal["knowledge", "drama", "mixed"] = "knowledge"
    diarize: bool = True
    bilingual: bool = False
    box_backdrop: bool = False
    burn_subtitles: bool = False
    skip_separate: bool = False
    pause_after_translate: bool = True
    erase_hardsubs: bool | None = None
    erase_watermark: bool = False
    watermark_provider: str | None = None
    watermark_box: str | None = None
    erase_mode: Literal["fast", "clean"] = "fast"
    video_bitrate: str | None = None
    glossary: dict[str, str] = Field(default_factory=dict)
    subtitle_style: SubtitleStyle = Field(default_factory=SubtitleStyle)

    @field_validator("source_lang", "target_lang", mode="before")
    @classmethod
    def _validate_lang(cls, v: object) -> str:
        if not isinstance(v, str):
            raise ValueError("Language must be 'zh' or 'en'.")
        return validate_supported_lang(v)

    # Optional provider overrides
    separator_provider: str | None = None
    asr_provider: str | None = None
    translate_provider: str | None = None
    translate_model: str | None = None
    dub_provider: str | None = None
    detect_provider: str | None = None
    erase_provider: str | None = None

    # Optional remote fetch preferences
    fetch_quality: str = "best"
    fetch_codec: Literal["auto", "avc", "hevc", "av1"] = "auto"
    fetch_part: int | None = None
    fetch_cookies_from_browser: str | None = "auto"
    fetch_cookie: str | None = None


class ProjectMeta(BaseModel):
    """Project metadata stored in `<project_dir>/project.json`."""

    schema_version: str = "1.0"
    project_id: str
    title: str
    source_type: Literal["local", "remote"] = "local"
    source_uri: str
    local_source_path: str | None = None
    cover_url: str | None = None
    created_at: str
    updated_at: str
    config: ProjectConfig = Field(default_factory=ProjectConfig)
    speaker_names: dict[str, str] = Field(default_factory=dict)
    dirty_dub_segment_ids: list[str] = Field(default_factory=list)
    stale_stages: list[str] = Field(default_factory=list)


class MediaTracksInfo(BaseModel):
    """Available audio/video preview tracks for a project."""

    source_video: str | None = None
    clean_video: str | None = None
    final_video: str | None = None
    source_audio: str | None = None
    vocals: str | None = None
    bgm: str | None = None
    dubbed_audio: str | None = None
    srt_path: str | None = None
    ass_path: str | None = None


class ProjectSummary(BaseModel):
    """Lightweight project card view for the Projects home page."""

    project_id: str
    title: str
    dir_path: str
    source_type: Literal["local", "remote"]
    source_uri: str
    solution: SolutionMode
    source_lang: str = "zh"
    target_lang: str = "en"
    category: Literal["knowledge", "drama", "mixed"]
    created_at: str
    updated_at: str
    duration_sec: float | None = None
    width: int | None = None
    height: int | None = None
    thumbnail_url: str | None = None
    total_elapsed_sec: float = 0.0
    estimated_cost_cny: float = 0.0
    stages: list[StageStatus] = Field(default_factory=list)
    completed_stages: int = 0
    total_stages: int = 0
    has_final_video: bool = False
    dirty_dub_count: int = 0
    stale_stages: list[str] = Field(default_factory=list)
    active_job_id: str | None = None
    active_job_status: JobStatus | None = None
    active_job_stage: str | None = None


class ProjectDetail(ProjectSummary):
    """Full project metadata + available tracks for the Studio workbench."""

    config: ProjectConfig
    speaker_names: dict[str, str] = Field(default_factory=dict)
    dirty_dub_segment_ids: list[str] = Field(default_factory=list)
    media_tracks: MediaTracksInfo = Field(default_factory=MediaTracksInfo)


class ReviewSegment(BaseModel):
    """Merged per-utterance view across atoms 03/04/05/06 for Studio review."""

    segment_id: str
    index: int
    start_sec: float
    end_sec: float
    aligned_start_sec: float | None = None
    aligned_end_sec: float | None = None
    speaker_id: str
    source_text: str
    translated_text: str = ""
    target_duration_sec: float
    estimated_speed_ratio: float | None = None
    applied_speed_ratio: float | None = None
    dub_duration_sec: float | None = None
    has_dub_audio: bool = False
    dub_audio_url: str | None = None
    is_dirty: bool = False


class SpeakerView(BaseModel):
    """Speaker metadata and reference clip preview URL."""

    speaker_id: str
    display_name: str
    duration_sec: float | None = None
    estimated_snr_db: float | None = None
    segment_count: int = 0
    has_ref_audio: bool = False
    ref_audio_url: str | None = None


class ReviewPayload(BaseModel):
    """Complete Studio workbench data snapshot for a project."""

    project_id: str
    source_lang: str
    target_lang: str
    has_transcript: bool = False
    has_translation: bool = False
    has_dub: bool = False
    has_mix: bool = False
    has_erase: bool = False
    has_render: bool = False
    segments: list[ReviewSegment] = Field(default_factory=list)
    speakers: list[SpeakerView] = Field(default_factory=list)
    glossary: dict[str, str] = Field(default_factory=dict)
    dirty_dub_segment_ids: list[str] = Field(default_factory=list)
    stale_stages: list[str] = Field(default_factory=list)
    subtitle_style: SubtitleStyle = Field(default_factory=SubtitleStyle)
    bilingual: bool = False
    box_backdrop: bool = False
    burn_subtitles: bool = False
    rendered_burn_subtitles: bool | None = None
    video_bitrate: str | None = None
    media_tracks: MediaTracksInfo = Field(default_factory=MediaTracksInfo)


class JobRecord(BaseModel):
    """Serializable state of a single background worker job."""

    job_id: str
    project_id: str
    project_title: str
    kind: JobKind
    status: JobStatus = "queued"
    current_stage: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = "排队等待中…"
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    logs: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class CreateProjectRequest(BaseModel):
    title: str | None = None
    source_type: Literal["local", "remote"] = "local"
    source_uri: str
    cover_url: str | None = None
    config: ProjectConfig = Field(default_factory=ProjectConfig)
    auto_start: bool = True


class SniffRequest(BaseModel):
    url: str
    part: int | None = None
    cookies_from_browser: str | None = "auto"
    cookie_string: str | None = None


class SegmentPatchItem(BaseModel):
    segment_id: str
    source_text: str | None = None
    translated_text: str | None = None
    speaker_id: str | None = None


class UpdateSegmentsRequest(BaseModel):
    segments: list[SegmentPatchItem]


class UpdateGlossaryRequest(BaseModel):
    glossary: dict[str, str]


class UpdateSpeakersRequest(BaseModel):
    speaker_names: dict[str, str]


class UpdateRenderSettingsRequest(BaseModel):
    bilingual: bool | None = None
    box_backdrop: bool | None = None
    burn_subtitles: bool | None = None
    video_bitrate: str | None = None
    subtitle_style: SubtitleStyle | None = None


class CreateJobRequest(BaseModel):
    kind: JobKind = "run_pipeline"
    resume: bool = True
    stop_after: StageId | None = None
    segment_ids: list[str] | None = None
    auto_remix_render: bool = False
    force_stages: list[StageId] = Field(default_factory=list)


class ProviderOption(BaseModel):
    """User-facing provider option metadata for Studio UI selectors."""

    id: str
    label: str
    description: str = ""
    recommended: bool = False
    requires_clean_vocals: bool = False


class SystemInfo(BaseModel):
    platform: str
    work_dir: str
    ffmpeg_ready: bool
    llm_configured: bool
    hf_token_configured: bool
    providers: dict[str, list[str]]
    dub_providers: list[ProviderOption] = Field(default_factory=list)
    defaults: dict[str, str]
