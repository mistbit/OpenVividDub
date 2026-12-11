"""Shared ISO language normalization and display utilities (stdlib-only)."""

from __future__ import annotations

SUPPORTED_LANGS: tuple[str, ...] = ("zh", "en")

_EXACT_ALIASES: dict[str, str] = {
    "auto": "auto",
    "chinese": "zh",
    "mandarin": "zh",
    "cmn": "zh",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "zh-sg": "zh",
    "zh-tw": "zh",
    "zh-hant": "zh",
    "zh-hk": "zh",
    "english": "en",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "en-au": "en",
    "en-ca": "en",
}

_PREFIX_ALIASES: dict[str, str] = {
    "zh": "zh",
    "cmn": "zh",
    "en": "en",
}

LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "zh": "Simplified Chinese",
    "en": "English",
}

SPOKEN_LANGUAGE_NAMES: dict[str, str] = {
    "en": "natural spoken American English",
    "zh": "natural spoken Simplified Chinese",
}


def normalize_lang_code(lang: str | None, *, default: str = "zh") -> str:
    """Normalize regional/verbose language tags (e.g. `en-US`, `zh-Hans`) to canonical codes."""
    raw = (lang or "").strip().lower().replace("_", "-")
    if not raw:
        return default
    if raw in _EXACT_ALIASES:
        return _EXACT_ALIASES[raw]
    primary = raw.split("-", 1)[0]
    if primary in _PREFIX_ALIASES:
        return _PREFIX_ALIASES[primary]
    return primary or default


def validate_supported_lang(
    lang: str | None,
    *,
    default: str | None = None,
    allow_auto: bool = False,
) -> str:
    """Normalize and validate that `lang` is supported (`'zh'` or `'en'`, or `'auto'`)."""
    raw = (lang or "").strip()
    if not raw and default is not None:
        raw = default
    norm = normalize_lang_code(raw, default="")
    if allow_auto and norm == "auto":
        return "auto"
    if norm in SUPPORTED_LANGS:
        return norm
    raise ValueError(
        f"Unsupported language '{lang}'. Only Chinese ('zh') and English ('en') are supported."
    )


def is_cjk_lang(lang: str | None) -> bool:
    """Return True if the normalized language code is a CJK script language (`zh`)."""
    return normalize_lang_code(lang, default="") == "zh"


def is_zh_lang(lang: str | None) -> bool:
    """Return True if the normalized language code represents Mandarin/Chinese (`zh`)."""
    return normalize_lang_code(lang, default="") == "zh"
