"""Hard-subtitle detection, erasure, and subtitle rendering schemas (Atoms 07, 08)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BBox(BaseModel):
    """Pixel bounding box [x1, y1, x2, y2] in source video coordinates."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


class SubtitleMaskEvent(BaseModel):
    """Detected text or watermark region over a contiguous frame/time interval."""

    event_id: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    bbox: BBox
    line_bboxes: list[BBox] = Field(default_factory=list)
    mask_image_path: str | None = None
    text: str = ""
    category: Literal["subtitle", "title", "scene", "logo", "watermark"] = "subtitle"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class SubtitleMaskDoc(BaseModel):
    """Output contract of Atom 07A (`detect_subs`)."""

    schema_version: str = "1.0"
    provider: str
    video_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    roi: BBox | None = None
    watermark_checked: bool = False
    events: list[SubtitleMaskEvent] = Field(default_factory=list)
    elapsed_sec: float = Field(ge=0)


class EraseResult(BaseModel):
    """Output contract of Atom 07B (`erase`)."""

    schema_version: str = "1.0"
    provider: str
    mode: Literal["fast", "clean"] = "fast"
    watermark_provider: str | None = None
    erased_watermarks: int = Field(default=0, ge=0)
    input_video_path: str
    mask_doc_path: str
    clean_video_path: str
    elapsed_sec: float = Field(ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)


class SubtitleStyle(BaseModel):
    """Resolution-adaptive ASS subtitle styling (480p to 4K via PlayRes)."""

    font_name: str = "Arial"
    font_size_1080p: int = Field(default=54, gt=0)
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H00000000"
    back_color: str = "&H64000000"
    outline_width: float = Field(default=2.5, ge=0)
    shadow_depth: float = Field(default=1.5, ge=0)
    margin_v_ratio: float = Field(default=0.06, gt=0, lt=0.4)
    bilingual: bool = False
    max_lines: int = Field(default=2, ge=1, le=3)


class RenderResult(BaseModel):
    """Output contract of Atom 08 (`render`)."""

    schema_version: str = "1.0"
    output_video_path: str
    srt_path: str | None = None
    ass_path: str | None = None
    burned_subtitles: bool | None = None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_sec: float = Field(ge=0)
    elapsed_sec: float = Field(ge=0)
