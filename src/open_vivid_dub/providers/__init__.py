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

__all__ = [
    "BaseDubber",
    "BaseSeparator",
    "BaseSubDetector",
    "BaseSubEraser",
    "BaseTranscriber",
    "BaseTranslator",
    "ProviderRegistry",
]
