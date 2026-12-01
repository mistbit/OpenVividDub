"""Provider abstractions and registries for OpenVividDub."""

from open_vivid_dub.providers.base import (
    BaseDubber,
    BaseSeparator,
    BaseSubDetector,
    BaseSubEraser,
    BaseTranscriber,
    BaseTranslator,
    ProviderRegistry,
)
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
    "DEFAULT_MODEL_FILES",
    "DEFAULT_WHISPER_REPOS",
    "SEPARATOR_REGISTRY",
    "TRANSCRIBER_REGISTRY",
    "TRANSLATOR_REGISTRY",
    "BaseDubber",
    "BaseSeparator",
    "BaseSubDetector",
    "BaseSubEraser",
    "BaseTranscriber",
    "BaseTranslator",
    "MLXAudioSeparatorProvider",
    "MLXWhisperTranscriber",
    "OpenAICompatTranslator",
    "ProviderRegistry",
    "PyannoteDiarizer",
    "Qwen3ASRTranscriber",
    "SpeakerTurn",
]
