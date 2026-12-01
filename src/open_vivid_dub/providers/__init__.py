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

__all__ = [
    "DEFAULT_MODEL_FILES",
    "SEPARATOR_REGISTRY",
    "BaseDubber",
    "BaseSeparator",
    "BaseSubDetector",
    "BaseSubEraser",
    "BaseTranscriber",
    "BaseTranslator",
    "MLXAudioSeparatorProvider",
    "ProviderRegistry",
]
