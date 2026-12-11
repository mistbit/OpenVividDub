"""Pluggable remote video fetcher registry & platform router."""

from __future__ import annotations

from open_vivid_dub.config import get_settings
from open_vivid_dub.providers.base import BaseVideoFetcher, ProviderRegistry
from open_vivid_dub.providers.fetch_bilibili import BilibiliFetcher
from open_vivid_dub.providers.fetch_ytdlp import YtDlpFetcher

FETCHER_REGISTRY: ProviderRegistry[BaseVideoFetcher] = ProviderRegistry("fetcher")
FETCHER_REGISTRY.register("bilibili", BilibiliFetcher)
FETCHER_REGISTRY.register("yt_dlp", YtDlpFetcher)

_FALLBACK_FETCHERS = frozenset({"yt_dlp"})


def _ordered_fetcher_names() -> list[str]:
    """Return site-specific fetchers before generic URL fallback fetchers."""
    names = FETCHER_REGISTRY.list_names()
    specific = [n for n in names if n not in _FALLBACK_FETCHERS]
    fallback = [n for n in names if n in _FALLBACK_FETCHERS]
    return specific + fallback


def resolve_fetcher(source: str, *, provider: str | None = None) -> BaseVideoFetcher:
    """Resolve the matching `BaseVideoFetcher` explicitly or by sniffing `source`."""
    prov_name = provider if provider is not None else get_settings().fetch_provider
    if prov_name and prov_name.lower() != "auto":
        return FETCHER_REGISTRY.create(prov_name)

    for name in _ordered_fetcher_names():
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
    for name in _ordered_fetcher_names():
        if FETCHER_REGISTRY.create(name).supports(source):
            return True
    return False
