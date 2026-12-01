# OpenVividDub

Modular, benchmark-driven AI video translation, expressive voice cloning dubbing, and hard-subtitle localization toolkit (inspired by VividDub, designed first for Chinese-to-Global `zh -> en` short-drama and knowledge videos).

## Architecture: 8 Atomic Capabilities

Every stage runs independently as both a Python SDK function and an `ovd` CLI subcommand, sharing strict Pydantic data contracts and pluggable local/cloud providers:

1. `01_ingest` — Local file / `yt-dlp` URL acquisition, `ffprobe` inspection, 48k stereo + 16k mono WAV extraction *(implemented)*
2. `02_separate` — Vocal / BGM & SFX separation (`Mel-Band RoFormer` MLX)
3. `03_transcribe` — ASR + word alignment + multi-speaker diarization + speaker reference extraction
4. `04_translate` — Context-aware spoken translation with duration budget & glossary control
5. `05_dub` — Zero-shot emotional voice cloning (`Qwen3-TTS` MLX / `MiniMax` / `Fish Audio` / `ElevenLabs`)
6. `06_mix` — Bounded pitch-preserving duration sync + BGM audio ducking + EBU R128 loudness
7. `07_erase` — Hard-subtitle detection (`RapidOCR` + title/logo filtering) + fast/clean erasure
8. `08_render` — Resolution-adaptive 480p–4K ASS subtitle rendering & hardware-accelerated encode

## Quickstart

```bash
uv sync --extra dev
cp .env.example .env

# Check local environment, FFmpeg filters, installed extras, and API keys
uv run ovd doctor

# List benchmark cases
uv run ovd bench list

# Generate an offline 3s smoke fixture and run Atom 01 verification + report
uv run ovd bench init-smoke
uv run ovd bench run --case tc00_smoke

# Run automated tests
uv run pytest
```
