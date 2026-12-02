"""Data contracts for local, platform-targeted publishing packages."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

LanguageTag = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8})*$", max_length=63)
]


class PublishMetadata(BaseModel):
    """Operator-supplied metadata; unknown review decisions stay unset."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1)
    description: str = ""
    video_language: LanguageTag
    rights_confirmed: bool | None = None
    made_for_kids: bool | None = None
    contains_synthetic_media: bool | None = None


class PublishCheck(BaseModel):
    severity: Literal["error", "warning", "review"]
    code: str
    message: str


class PublishSubtitle(BaseModel):
    path: str
    language: LanguageTag


class PublishManifest(BaseModel):
    """Paths are relative to the package directory and portable between machines."""

    schema_version: str = "1.0"
    platform: str
    metadata: PublishMetadata
    video_path: str
    title_path: str
    description_path: str
    thumbnail_path: str | None = None
    subtitles: list[PublishSubtitle] = Field(default_factory=list)
    checks: list[PublishCheck] = Field(default_factory=list)
