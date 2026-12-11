"""Application configuration loaded from environment variables or `.env`."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global settings for OpenVividDub atoms and pluggable providers."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    work_dir: Path = Field(default=Path("./work"), alias="OVD_WORK_DIR")
    log_level: str = Field(default="INFO", alias="OVD_LOG_LEVEL")

    # Provider selection
    separator_provider: str = Field(default="bs_roformer", alias="OVD_SEPARATOR_PROVIDER")
    asr_provider: str = Field(default="qwen3_asr", alias="OVD_ASR_PROVIDER")
    whisper_model: str = Field(
        default="mlx-community/whisper-large-v3-turbo",
        alias="OVD_WHISPER_MODEL",
    )
    translate_provider: str = Field(default="openai_compat", alias="OVD_TRANSLATE_PROVIDER")
    dub_provider: str = Field(default="qwen3_mlx", alias="OVD_DUB_PROVIDER")
    detect_subs_provider: str = Field(default="auto", alias="OVD_DETECT_SUBS_PROVIDER")
    erase_provider: str = Field(default="lama_mps", alias="OVD_ERASE_PROVIDER")
    watermark_erase_provider: str | None = Field(
        default=None, alias="OVD_WATERMARK_ERASE_PROVIDER"
    )

    # Free / optional tokens
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")

    # Remote video fetcher auth & network defaults (never logged or serialized)
    fetch_provider: str = Field(default="auto", alias="OVD_FETCH_PROVIDER")
    fetch_cookies_file: Path | None = Field(default=None, alias="OVD_FETCH_COOKIES_FILE")
    fetch_cookie: str | None = Field(default=None, alias="OVD_FETCH_COOKIE")
    fetch_cookies_from_browser: str | None = Field(
        default="chrome",
        alias="OVD_FETCH_COOKIES_FROM_BROWSER",
    )
    fetch_proxy: str | None = Field(default=None, alias="OVD_FETCH_PROXY")

    # Translation & judge LLM keys
    llm_base_url: str = Field(default="https://api.deepseek.com/v1", alias="OVD_LLM_BASE_URL")
    llm_model: str = Field(default="deepseek-chat", alias="OVD_LLM_MODEL")
    llm_api_key: str | None = Field(default=None, alias="OVD_LLM_API_KEY")
    judge_llm_model: str | None = Field(default=None, alias="OVD_JUDGE_LLM_MODEL")


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment."""
    return Settings()
