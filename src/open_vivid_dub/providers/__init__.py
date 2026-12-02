"""Provider abstractions and registries for OpenVividDub."""

from open_vivid_dub.providers.base import (
    BaseDubber,
    BaseSeparator,
    BaseSubDetector,
    BaseSubEraser,
    BaseTranscriber,
    BaseTranslator,
    BaseVideoFetcher,
    ProviderRegistry,
)
from open_vivid_dub.providers.dubbers import (
    DEFAULT_CHATTERBOX_MODEL,
    DEFAULT_QWEN3_TTS_MODEL,
    DUBBER_REGISTRY,
    ChatterboxMLXDubber,
    Qwen3MLXDubber,
)
from open_vivid_dub.providers.erase_neural import (
    LaMaMPSSubEraser,
    ProPainterMPSSubEraser,
)
from open_vivid_dub.providers.erasers import (
    SUB_DETECTOR_REGISTRY,
    SUB_ERASER_REGISTRY,
    AppleVisionSubDetector,
    OpenCVFastSubEraser,
    RapidOCRSubDetector,
)
from open_vivid_dub.providers.fetch_bilibili import BilibiliFetcher
from open_vivid_dub.providers.fetchers import FETCHER_REGISTRY, can_fetch_source, resolve_fetcher
from open_vivid_dub.providers.separators import (
    DEFAULT_MODEL_FILES,
    SEPARATOR_REGISTRY,
    MLXAudioSeparatorProvider,
)
from open_vivid_dub.providers.transcribers import (
    DEFAULT_WHISPER_REPOS,
    TRANSCRIBER_REGISTRY,
    MLXWhisperTranscriber,
    PyannoteDiarizer,
    Qwen3ASRTranscriber,
    SpeakerTurn,
)
from open_vivid_dub.providers.translators import (
    TRANSLATOR_REGISTRY,
    OpenAICompatTranslator,
)

__all__ = [
    "DEFAULT_CHATTERBOX_MODEL",
    "DEFAULT_MODEL_FILES",
    "DEFAULT_QWEN3_TTS_MODEL",
    "DEFAULT_WHISPER_REPOS",
    "DUBBER_REGISTRY",
    "FETCHER_REGISTRY",
    "SEPARATOR_REGISTRY",
    "SUB_DETECTOR_REGISTRY",
    "SUB_ERASER_REGISTRY",
    "TRANSCRIBER_REGISTRY",
    "TRANSLATOR_REGISTRY",
    "AppleVisionSubDetector",
    "BaseDubber",
    "BaseSeparator",
    "BaseSubDetector",
    "BaseSubEraser",
    "BaseTranscriber",
    "BaseTranslator",
    "BaseVideoFetcher",
    "BilibiliFetcher",
    "ChatterboxMLXDubber",
    "LaMaMPSSubEraser",
    "MLXAudioSeparatorProvider",
    "MLXWhisperTranscriber",
    "OpenAICompatTranslator",
    "OpenCVFastSubEraser",
    "ProPainterMPSSubEraser",
    "ProviderRegistry",
    "PyannoteDiarizer",
    "Qwen3ASRTranscriber",
    "Qwen3MLXDubber",
    "RapidOCRSubDetector",
    "SpeakerTurn",
    "can_fetch_source",
    "resolve_fetcher",
]
