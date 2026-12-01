"""Pluggable provider abstract interfaces and lightweight registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from open_vivid_dub.schemas import (
    BBox,
    DubManifest,
    EraseResult,
    SeparateResult,
    SpeakerRef,
    SubtitleMaskDoc,
    TranscriptDoc,
    TranslatedDoc,
)


class ProviderRegistry[TProvider]:
    """Simple name-to-factory registry so local and cloud providers hot-swap cleanly."""

    def __init__(self, domain: str) -> None:
        self.domain = domain
        self._factories: dict[str, Callable[..., TProvider]] = {}

    def register(self, name: str, factory: Callable[..., TProvider]) -> None:
        self._factories[name] = factory

    def create(self, name: str, **kwargs: object) -> TProvider:
        if name not in self._factories:
            available = ", ".join(sorted(self._factories)) or "(none registered)"
            raise KeyError(f"Unknown {self.domain} provider '{name}'. Available: {available}")
        return self._factories[name](**kwargs)

    def list_names(self) -> list[str]:
        return sorted(self._factories)


class BaseSeparator(ABC):
    name: str

    @abstractmethod
    def separate(self, input_audio: Path, output_dir: Path) -> SeparateResult:
        """Separate speech vocals from background music and sound effects."""


class BaseTranscriber(ABC):
    name: str

    @abstractmethod
    def transcribe(
        self,
        vocals_audio: Path,
        output_dir: Path,
        *,
        language: str | None = "zh",
        diarize: bool = True,
    ) -> TranscriptDoc:
        """Transcribe vocals with word timestamps, speaker labels, and speaker refs."""


class BaseTranslator(ABC):
    name: str

    @abstractmethod
    def translate(
        self,
        transcript: TranscriptDoc,
        *,
        target_lang: str = "en",
        glossary: dict[str, str] | None = None,
        category: Literal["knowledge", "drama", "mixed"] = "knowledge",
    ) -> TranslatedDoc:
        """Context-aware spoken translation with duration budget awareness."""


class BaseDubber(ABC):
    name: str

    @abstractmethod
    def dub(
        self,
        translated: TranslatedDoc,
        speaker_refs: list[SpeakerRef],
        output_dir: Path,
    ) -> DubManifest:
        """Synthesize voice-cloned speech per segment."""


class BaseSubDetector(ABC):
    name: str

    @abstractmethod
    def detect(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        roi: BBox | None = None,
    ) -> SubtitleMaskDoc:
        """Detect hardcoded subtitle regions and filter out non-subtitle text."""


class BaseSubEraser(ABC):
    name: str

    @abstractmethod
    def erase(
        self,
        video_path: Path,
        mask_doc: SubtitleMaskDoc,
        output_dir: Path,
        *,
        mode: Literal["fast", "clean"] = "fast",
    ) -> EraseResult:
        """Erase hardcoded subtitles using fast local or clean cloud inpainting."""
