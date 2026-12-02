"""Pluggable remote video fetcher registry & platform router."""

from __future__ import annotations

from open_vivid_dub.config import get_settings
from open_vivid_dub.providers.base import BaseVideoFetcher, ProviderRegistry
from open_vivid_dub.providers.fetch_bilibili import BilibiliFetcher

FETCHER_REGISTRY: ProviderRegistry[BaseVideoFetcher] = ProviderRegistry("fetcher")
FETCHER_REGISTRY.register("bilibili", BilibiliFetcher)


def resolve_fetcher(source: str, *, provider: str | None = None) -> BaseVideoFetcher:
    """Resolve the matching `BaseVideoFetcher` explicitly or by sniffing `source`."""
    prov_name = provider if provider is not None else get_settings().fetch_provider
    if prov_name and prov_name.lower() != "auto":
        return FETCHER_REGISTRY.create(prov_name)

    for name in FETCHER_REGISTRY.list_names():
        candidate = FETCHER_REGISTRY.create(name)
        if candidate.supports(source):
            return candidate

    supported = ", ".join(FETCHER_REGISTRY.list_names()) or "(none)"
    raise ValueError(
        f"No registered video fetcher supports '{source}'. "
        f"Currently supported platforms: {supported}."
    )


def can_fetch_source(source: str) -> bool:
    """Return True if any registered `BaseVideoFetcher` supports `source`."""
    for name in FETCHER_REGISTRY.list_names():
        if FETCHER_REGISTRY.create(name).supports(source):
            return True
    return False
