# OpenVividDub

**A modular, benchmark-driven open-source AI video localization engine** — covering vocal/BGM separation, Chinese speech transcription & multi-speaker diarization, context- and duration-aware spoken translation, zero-shot cross-lingual voice-cloning dubbing, formant-preserving audio mastering, smart hard-subtitle detection & erasure, and resolution-adaptive subtitle rendering.

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20|%203.12-3776AB.svg)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-MLX%20Optimized-000000.svg)](#requirements--installation)

> 🌐 **English** | [简体中文](README_ZH.md)

OpenVividDub is purpose-built for **Chinese → English (`zh → en`)** localization of `16:9` knowledge explainers and `9:16` vertical short dramas. It follows a strict engineering philosophy: **"build automated evaluation benchmarks first, validate every atomic stage independently, and compose turnkey pipelines freely."**

- **8 Standalone Atomic Capabilities**: Each stage communicates via strict Pydantic schemas and can be invoked individually via CLI / Python SDK or chained into a one-command pipeline.
- **Local-First Web Studio UI (`ovd ui`)**: A minimalist Apple/Google-inspired React + FastAPI workbench with project gallery, Bilibili/URL remote sniffing (`ovd fetch`), 9-stage pipeline progress, multi-track A/V preview (source / erased clean video / final render + original / vocals / BGM / dubbed mix), live WYSIWYG subtitle styling, per-segment editing & incremental single-line re-dubbing, and isolated serial subprocess execution to protect 16 GB unified memory.
- **3 Turnkey End-to-End Solutions**: `full` (voice-cloned dubbing + hard-subtitle erasure + new subtitles), `dub` (voice-cloned dubbing & mastering only), and `sub` (hard-subtitle erasure + new English/bilingual subtitles while preserving original audio).
- **Apple Silicon Local-First + Hot-Swappable Providers**: 7 of the 8 stages run 100% locally via MLX / FFmpeg with zero per-minute fees; only translation calls a low-cost OpenAI-compatible LLM API (measured at **~¥0.003 per 54s video**). Built-in `ProviderRegistry` enables one-line swaps to commercial TTS (MiniMax / Fish Audio) or cloud neural video inpainting.
- **Automated 8-Dimensional Benchmark Suite**: Includes `L0` offline smoke & core ground-truth cases, `L1` 14-scenario stress suite, and `L2` 35+ hours of open Chinese audio/video pools — generating SI-SDR, CER, DER, GEMBA-MQM, cross-lingual SIM, LUFS, non-mask PSNR, VMAF, and `--baseline` regression diff reports in one command.

---

## Table of Contents

- [Architecture & 8 Atomic Capabilities](#architecture--8-atomic-capabilities)
- [Web Studio UI (`ovd ui`)](#web-studio-ui-ovd-ui)
- [Requirements & Installation](#requirements--installation)
- [Quickstart](#quickstart)
  - [Prepare a publishing package](#prepare-a-publishing-package)
- [Benchmark Suite](#benchmark-suite)
- [Reproducing Benchmarks](#reproducing-benchmarks)
- [Measured Benchmark Results](#measured-benchmark-results)
- [Known Boundaries & Commercial Upgrades](#known-boundaries--commercial-upgrades)
- [Project Structure](#project-structure)
- [License & Acknowledgments](#license--acknowledgments)

---

## Architecture & 8 Atomic Capabilities

```mermaid
flowchart LR
    A["01 Ingest<br/>Probe + 48k/16k WAV Extract"] --> B["02 Separate<br/>BS-RoFormer MLX Vocals/BGM"]
    B --> C["03 Transcribe<br/>Qwen3-ASR + Pyannote/WeSpeaker"]
    C --> D["04 Translate<br/>Global Context + Duration Budget"]
    D --> E["05 Dub<br/>Qwen3-TTS MLX Zero-Shot Clone"]
    E --> F["06 Mix<br/>Pause Borrow + Rubberband + -14 LUFS"]
    B -. "Clean BGM Stem" .-> F
    A --> G["07A Detect Subs<br/>Apple Vision ANE / RapidOCR + Band Prior"]
    G --> H["07B Erase<br/>Static Borrow + ROI-LaMa / ProPainter MPS"]
    F --> I["08 Render<br/>Adaptive ASS/SRT + VideoToolbox"]
    H --> I
```

### 8 Atomic Contracts & Default Local Engines

| Atom | CLI Command | Default Local Engine | Primary Outputs | Automated Verification Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **01 Ingest** | `ovd ingest` *(+ `ovd fetch`)* | `ffprobe` / `ffmpeg` / `FETCHER_REGISTRY` (`bilibili`) + `yt-dlp` | `media_info.json`, `audio_48k.wav`, `audio_16k.wav` | 48kHz/16kHz spec check, A/V drift `<= 50 ms` |
| **02 Separate** | `ovd separate` | `BS-RoFormer` (MLX, `overlap=8`) | `vocals.wav`, `bgm.wav` | `vocals/bgm SI-SDR`, residual vocal leakage in BGM |
| **03 Transcribe** | `ovd transcribe` | `Qwen3-ASR-1.7B-8bit` + `ForcedAligner-0.6B` + Pyannote 3.1 + WeSpeaker | `transcript.json`, `speaker_refs/*.wav` | `CER`, `DER`, speaker confusion rate, exact speaker count |
| **04 Translate** | `ovd translate` | `OpenAICompatTranslator` (DeepSeek / OpenAI / Moonshot, etc.) | `translation_<lang>.json` (global story guide + glossary) | `chrF`, speech-rate ratio `<= 1.25x`, glossary hit rate, cross-family `GEMBA-MQM` |
| **05 Dub** | `ovd dub` | `Qwen3-TTS-12Hz-1.7B-Base-8bit` (MLX x-vector) | `dub_manifest.json`, `segments/*.wav` | Round-trip English `ASR WER`, WeSpeaker cross-lingual `SIM`, duration ratio |
| **06 Mix** | `ovd mix` | Pause-borrowing scheduler + `ffmpeg-full` `librubberband` + EBU R128 | `dubbed_audio_48k.wav`, `aligned_<lang>.json` | Zero overlaps (`overlap=0`), `-14.0 LUFS`, true peak `<= -1.0 dBFS` |
| **07A/B Erase** | `ovd detect-subs` / `ovd erase` | `auto` (`apple_vision` ANE on macOS / `rapidocr`, 2-stage Y-band prior + tight per-line masks) + `lama_mps` (or `fast_opencv` / `propainter_mps`) | `subtitle_masks.json`, `clean_video.mp4` | Detection `F1`/`IoU`, logo `FP`, non-mask `PSNR`, `VMAF`, temporal flicker |
| **08 Render** | `ovd render` | Adaptive `PlayRes` ASS/SRT + `h264_videotoolbox` (auto fallback to `libx264`) | `final_dubbed.mp4`, `subtitles_<lang>.ass`, `subtitles_<lang>.srt` | Resolution match, A/V drift `<= 50 ms`, zero subtitle overlaps/overflow |

### Three Turnkey End-to-End Solutions (`ovd run --solution`)

| Solution Mode | Pipeline Stages | Best For |
| :--- | :--- | :--- |
| **`full`** *(default)* | `01 → 02 → 03 → 04 → 05 → 06 → 07A → 07B → 08` | Full video localization: voice-cloned dubbing + hard-subtitle removal + English or bilingual subtitles |
| **`dub`** | `01 → 02 → 03 → 04 → 05 → 06 → 08` | Voice-cloned dubbing & mastered BGM mix only, keeping original video untouched |
| **`sub`** | `01 → 02 → 03 → 04 → 07A → 07B → 08` | Keep original Chinese audio/BGM, erase Chinese hardsubs, and burn new English/bilingual subtitles |

---

## Web Studio UI (`ovd ui`)

OpenVividDub ships a **local-first Web Studio UI** (`FastAPI` + `React 19` + `TypeScript` + `Tailwind CSS`) designed for human-in-the-loop review and surgical rework without re-running the entire pipeline:

![OpenVividDub Studio Workbench](docs/assets/studio_workbench.png)

<details>
<summary>View Projects Gallery Screenshot</summary>

![OpenVividDub Studio Projects Gallery](docs/assets/studio_home.png)

</details>

### Key UI Capabilities

- **Zero-Copy Local Import & Remote Sniffing (`ovd fetch`)**: Pick local videos directly via macOS Finder without duplicating large files, or paste a Bilibili / video URL to inspect cover, auth state (`VIP` / `Logged In` / `Guest 480P`), multi-part list, quality, and codec before downloading.
- **Pause-for-Review & Incremental Re-Dubbing**: Optionally auto-pause after `04 Translate`, edit transcripts/translations/glossary/speaker aliases, and trigger **single-segment or batch partial re-dubbing** (loads the local MLX TTS model once for only edited lines, then auto-remixes and re-renders while reusing the erased `07B` clean video).
- **Multi-Track A/V Comparison & Live Subtitle Styling**: Switch video layers (`Source` / `Erased Clean` / `Final Render`), blind-compare synchronized audio stems (`Embedded` / `Source` / `Vocals` / `BGM` / `Dubbed Mix`), and preview font size, bottom margin, bilingual lines, and translucent backdrop box in real time before rendering.
- **Memory-Safe Serial Worker Queue**: Heavy MLX / PyTorch stages execute one at a time in isolated short-lived worker subprocesses with live SSE progress/logs and instant cancellation, releasing unified memory cleanly on 16 GB Apple Silicon machines. Automatically discovers existing CLI output folders under `work/`.

### Build & Launch Studio UI

```bash
# 1. Install backend UI dependencies (FastAPI + Uvicorn)
uv sync --extra ui

# 2. Build the frontend static bundle once (requires Node 20+ & pnpm)
cd web && pnpm install && pnpm build && cd ..

# 3. Manage the background service with the built-in launcher script (recommended)
./ovd-ui.sh start --open   # start in background, wait for health check, and open browser
./ovd-ui.sh status         # check PID, health, URL, and log path
./ovd-ui.sh restart        # gracefully restart (pass --build to rebuild web/dist first)
./ovd-ui.sh stop           # gracefully stop the service
./ovd-ui.sh logs -f        # stream live logs

# Or run directly in the foreground:
uv run ovd ui
```

For frontend hot-reload development:

```bash
# Terminal 1: FastAPI API-only mode on :8765
uv run ovd ui --dev

# Terminal 2: Vite HMR dev server on :5173 (proxies /api to :8765)
cd web && pnpm dev
```

---

## Requirements & Installation

### 1. System & Hardware Requirements

- **Recommended Hardware**: macOS Apple Silicon (M1 / M2 / M3 / M4) with **16 GB+ unified memory** (8-bit MLX models run the entire pipeline smoothly on 16 GB machines).
- **Python**: `3.11` or `3.12` (3.13+ not yet supported; see [pyproject.toml](pyproject.toml)).
- **Package Manager**: [uv](https://docs.astral.sh/uv/) (`>= 0.5`).
- **Disk Space**: ~`6–8 GB` for base local model weights; an additional ~`7 GB` if downloading the full `L2` benchmark pool.

### 2. Install `ffmpeg-full` (Key Dependency)

Standard Homebrew `ffmpeg` omits `librubberband` (formant-preserving time-stretch), `libass` (ASS vector subtitles), or `libvmaf` (perceptual quality evaluation). On macOS, install **`ffmpeg-full`**:

```bash
brew install ffmpeg-full
```

> [media_tools.py](src/open_vivid_dub/media_tools.py) automatically probes `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg` (Apple Silicon) or `/usr/local/opt/ffmpeg-full/bin/ffmpeg` (Intel) without needing to override `PATH`; you can also specify explicit binaries via `OVD_FFMPEG_BIN` and `OVD_FFPROBE_BIN`.

### 3. Clone & Install Python Dependencies

```bash
git clone https://github.com/mistbit/OpenVividDub.git
cd OpenVividDub

# Full install (all 8 local MLX engines, evaluation metrics, and dev tools)
uv sync --all-extras
```

> **External Drive / Zero System-Disk Cache Tip**: To keep all Python packages, model weights (`~7.6 GB`), and portable `ffmpeg` completely inside the project directory (avoiding `~/.cache` and `/tmp` on your internal SSD), export:
> ```bash
> export UV_CACHE_DIR="$PWD/.cache/uv"
> export HF_HOME="$PWD/.cache/huggingface"
> export AUDIO_SEPARATOR_MODEL_DIR="$PWD/.cache/audio-separator/models"
> export TORCH_HOME="$PWD/.cache/torch"
> export TMPDIR="$PWD/.cache/tmp"
> # Optional: point explicitly to portable static ffmpeg/ffprobe binaries
> export OVD_FFMPEG_BIN="$PWD/.tools/bin/ffmpeg"
> export OVD_FFPROBE_BIN="$PWD/.tools/bin/ffprobe"
> ```

You can also install only the extras you need:

```bash
# Example: core framework + translation + subtitle erasure + dev tools
uv sync --extra translate --extra erase --extra dev

# Available extras:
#   separate   — mlx-audio-separator, torch
#   transcribe — mlx-audio, mlx-whisper, pyannote-audio, opencc
#   translate  — openai SDK
#   dub-local  — mlx-audio (Qwen3-TTS MLX)
#   dub-cloud  — httpx
#   erase        — rapidocr-onnxruntime, opencv-python-headless
#   erase-neural — torch, rapidocr-onnxruntime, opencv-python-headless (LaMa / ProPainter MPS)
#   eval       — numpy, scipy, jiwer, pyloudnorm, httpx
#   ui         — fastapi, uvicorn, python-multipart (Local Web Studio UI)
#   dev        — pytest, ruff
```

### 4. Configure `.env` & HuggingFace Authorization

```bash
cp .env.example .env
```

Fill in the two core credentials in `.env` (all other cloud API keys are optional):

1. **Translation LLM (Required for Atom 04)**: Any OpenAI-compatible chat endpoint (direct DeepSeek / OpenAI / Moonshot APIs are recommended to avoid third-party PII-masking proxies corrupting Chinese person names):
   ```dotenv
   OVD_LLM_BASE_URL=https://api.deepseek.com/v1
   OVD_LLM_MODEL=deepseek-chat
   OVD_LLM_API_KEY=your_api_key_here
   # Optional: cross-family GEMBA-MQM judge model to avoid self-evaluation bias
   OVD_JUDGE_LLM_MODEL=
   ```
2. **Local Multi-Speaker Diarization (Required for Atom 03 `diarize=True` & Atom 05 SIM eval — 100% Free)**:
   - Sign in to HuggingFace and accept the free access terms on [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
   - Generate a Read Token in HuggingFace Settings and set `HF_TOKEN=...` in `.env`.
   - Users in mainland China can also export `export HF_ENDPOINT=https://hf-mirror.com` for faster downloads.

### 5. Run Environment Diagnostics

```bash
uv run ovd doctor
```

Verify that `ffmpeg` resolves with `ass` / `drawtext` (and `rubberband` / `libvmaf` / `h264_videotoolbox`), and that required Python packages and keys show `PASS`.

---

## Quickstart

### Option A: One-Command End-to-End Localization (`ovd run`)

```bash
# 1. Full 16:9 knowledge video localization (dub + hardsub erase + English subs)
uv run ovd run path/to/knowledge_video.mp4 \
  --solution full \
  --category knowledge \
  --output work/demo_knowledge

# 2. Full 9:16 vertical short-drama localization (translucent box backdrop over erased zone)
uv run ovd run path/to/drama_ep01.mp4 \
  --solution full \
  --category drama \
  --box-backdrop \
  --output work/demo_drama

# 3. Subtitle-only localization (keep original Chinese speech, burn EN+ZH bilingual subs)
uv run ovd run path/to/video.mp4 \
  --solution sub \
  --bilingual \
  --output work/demo_bilingual

# 4. Zero-shot voice-cloning dubbing only (no video modification or burned subs)
uv run ovd run path/to/video.mp4 \
  --solution dub \
  --output work/demo_dub_only

# 5. Resume interrupted run, skip separation for pure speech, enforce custom glossary & bitrate
uv run ovd run path/to/video.mp4 \
  --solution full \
  --resume \
  --skip-separate \
  --glossary glossary.yaml \
  --bitrate 2500k \
  --output work/demo_resumed
```

> `source` accepts both local video paths and public video URLs supported by `yt-dlp`. Intermediate stage outputs are saved in `output/01_ingest` … `output/08_render`, the final rendered video is written to `output/08_render/final_dubbed.mp4`, and execution metadata is persisted to `output/pipeline_result.json`.

### Option B: Run Individual Atoms Step-by-Step

Every atom can run independently so you can inspect or hand-edit intermediate JSON/WAV files and resume from any stage:

```bash
uv run ovd ingest      input.mp4                                       -o work/demo/01_ingest
uv run ovd separate    work/demo/01_ingest/audio_48k.wav               -o work/demo/02_separate
uv run ovd transcribe  work/demo/02_separate/vocals.wav                -o work/demo/03_transcribe
uv run ovd translate   work/demo/03_transcribe/transcript.json         -o work/demo/04_translate --category knowledge
uv run ovd dub         work/demo/04_translate/translation_en.json \
                       -r work/demo/03_transcribe/transcript.json      -o work/demo/05_dub
uv run ovd mix         work/demo/05_dub/dub_manifest.json              -o work/demo/06_mix \
                       --bgm work/demo/02_separate/bgm.wav \
                       --translated work/demo/04_translate/translation_en.json
uv run ovd detect-subs input.mp4                                       -o work/demo/07_erase
uv run ovd erase       input.mp4 \
                       --masks work/demo/07_erase/subtitle_masks.json  -o work/demo/07_erase
uv run ovd render      work/demo/07_erase/clean_video.mp4              -o work/demo/08_render \
                       --audio work/demo/06_mix/dubbed_audio_48k.wav \
                       --subtitles work/demo/06_mix/aligned_en.json
```

### Fetch remote videos (`ovd fetch`)

`ovd fetch` provides a platform-agnostic remote video sniffing and downloading atom backed by `FETCHER_REGISTRY` (`bilibili` is currently implemented; additional platforms only require registering a `BaseVideoFetcher`). Registered sources passed to `ovd ingest` or `ovd run` automatically route through `ovd fetch`.

```bash
# 1. Sniff video metadata, auth status, parts, and unlocked streams without downloading
uv run ovd fetch "https://www.bilibili.com/video/BV1GJ411x7h7" --sniff-only

# 2. Download video + cover + subtitles (defaults to Chrome browser cookies when permitted)
uv run ovd fetch "BV1GJ411x7h7" -o work/fetch -q 1080p --codec avc --cover --subs

# 3. Download audio-only track (.m4a)
uv run ovd fetch "https://b23.tv/xxxxxx" -o work/fetch --audio-only

# 4. Explicit cookie options (for headless/restricted terminals; never commit cookies)
uv run ovd fetch "BV1GJ411x7h7" --cookies ~/.config/ovd/cookies.txt
uv run ovd fetch "BV1GJ411x7h7" --cookie "SESSDATA=...; buvid3=..."
uv run ovd fetch "BV1GJ411x7h7" --cookies-from-browser none   # force guest mode (480p max)
```

> Guest mode on Bilibili is capped at `480P` (`852×480`); logged-in cookies unlock `720P`/`1080P`, and VIP cookies unlock `1080P+`/`4K`/`HDR`/`Dolby`. If browser cookie access is denied by OS permissions, `ovd fetch` falls back to guest mode with a notice unless `--strict-auth` is set. Outputs include the downloaded `.mp4`/`.m4a`, `sniff_result.json`, and `fetch_result.json`.

### Prepare a publishing package

After rendering, `ovd prepare-publish` checks and bundles local materials for manual upload. The interface is platform-neutral; `youtube` is the currently supported target (standard videos, not Shorts-specific checks). No account, network access, or upload is involved.

Save `publish.json` with a title, an optional description, and the language spoken in the final video:

```json
{
  "title": "How it works",
  "description": "An introduction for English-speaking viewers.",
  "video_language": "en",
  "rights_confirmed": null,
  "made_for_kids": null,
  "contains_synthetic_media": null
}
```

```bash
uv run ovd prepare-publish --platform youtube \
  --pipeline-result work/demo_dub_only/pipeline_result.json \
  --metadata publish.json --subtitle-language en --thumbnail cover.png \
  --output work/publish/youtube-en
```

If you already have an exported video and don't need to include a subtitle or thumbnail, use:

```bash
uv run ovd prepare-publish --platform youtube --video final.mp4 \
  --metadata publish.json --output work/publish/youtube-en
```

- `--video` and `--pipeline-result` are mutually exclusive. If a pipeline result already lists an SRT, it is picked up automatically. Use `--subtitle captions.srt` to supply or replace it, and set `--subtitle-language` whenever an SRT is included. Keep that language separate from `video_language`, which describes the audio.
- `--thumbnail` is optional. For long-form YouTube videos, use a JPEG or PNG, ideally 16:9 and at least 640 pixels wide.
- The output directory must not already exist. It contains the unchanged video, any supplied SRT and thumbnail, `title.txt`, `description.txt`, and `publish_manifest.json`. The manifest uses relative paths so the entire directory can be moved or shared.

Preflight has three severities: `ERROR` blocks packaging (for example, an invalid subtitle time range), `WARNING` flags a recommendation (for example, a non-H.264 video), and `REVIEW` marks a decision the command cannot make for you. For the review fields in `publish.json`, use `null` for undecided, or fill in `true`/`false` after review; `rights_confirmed: false` blocks packaging.

In YouTube Studio, upload the copied video and add the title, description, and any supplied caption and thumbnail. Start with **Private** so you can preview the video, review the Studio copyright checks, and confirm audience and AI disclosure settings before making it public.

### Option C: Python SDK

```python
from pathlib import Path
from open_vivid_dub.pipeline import run_pipeline

result = run_pipeline(
    source=Path("input.mp4"),
    output_dir=Path("work/sdk_demo"),
    solution="full",          # "full" | "dub" | "sub"
    category="knowledge",     # "knowledge" | "drama" | "mixed"
    glossary={"大语言模型": "LLM"},
    bilingual=False,
    box_backdrop=False,
)
print(result.final_video_path, result.total_elapsed_sec, result.estimated_cost_cny)
```

---

## Benchmark Suite

To keep the repository lightweight and license-compliant, **Git tracks only declarative case specs and pass thresholds (`benchmarks/cases/*/case.yaml`)**, never large media binaries. All audio/video inputs and ground truths (`vocals.wav`, `bgm.wav`, `transcript.json`, `translation.json`, `diarization.rttm`, `subtitle_masks.json`, `clean_video.mp4`) are deterministically fetched and synthesized from open datasets via CLI.

### Tiered Design (L0 / L1 / L2)

| Tier | Build Command | Scale & Size | Coverage & Purpose |
| :--- | :--- | :--- | :--- |
| **L0 Offline Smoke** | `ovd bench init-smoke` | 1 case (`tc00_smoke`, 3s, ~200 KB) | Zero network, zero external downloads — CI & rapid sanity checks |
| **L0 Core Ground-Truth** | `ovd bench fetch --tier L0` | 4 end-to-end cases (~35–50 MB) | Synthesizes `tc01`, `tc02`, `tc03`, `tc05` from Google FLEURS + Seed-TTS-Eval + Blender *Tears of Steel* (CC-BY 3.0) |
| **L1 Multi-Scenario Dev** | `ovd bench fetch --tier L1` | 12 E2E cases + 2 pools (~1.5 GB) | Adds 8 stress scenarios (1.22x fast speech, 4-speaker overlap, `-6 dB` heavy electronic BGM, `+8 dB` noisy reverb, face+logo protection, top title + bottom yellow subs, 5-min longform) |
| **L2 Authoritative ZH Pool** | `ovd bench fetch-l2` | 6 open sources, **27,881 items / 35.17 hrs** (~6.6 GB) | Fetches `CH-SIMS` (`tc04` high-emotion drama), `AliMeeting Eval_Ali` (`l2_s04` real far-field 4-speaker meeting), `M3ED`, full `FLEURS`, full `Seed-TTS-Eval`, and `TencentARC/VTLayout` |

### Built-In End-to-End Video Cases (14 Ready + 2 Extension Slots)

| Case ID | Genre / Aspect | Duration / Segs / Speakers | Key Evaluation Focus |
| :--- | :---: | :---: | :--- |
| `tc01_knowledge_clean` | knowledge / `16:9` | 39.2s / 4 segs / 1 spk | Clean Mandarin ASR, translation, and cross-lingual voice cloning baseline |
| `tc02_knowledge_bgm_codeswitch` | knowledge / `16:9` | 53.7s / 4 segs / 1 spk | **Full 8-atom GT closed loop**: real BGM + hardsubs + top-right corner logo + full GT |
| `tc03_drama_dialogue_overlap` | drama / `9:16` | 51.7s / 9 segs / 3 spks | 3-speaker drama dialogue, overlapping turns, BGM separation & exact RTTM |
| `tc04_drama_high_emotion` | drama / `9:16` | 25.3s / 8 segs / 2 spks | Real CH-SIMS high-emotion rapid Chinese film dialogue (`fetch-l2 -s ch_sims`) |
| `tc05_drama_dynamic_hardsub` | drama / `9:16` | 43.8s / 3 segs / 1 spk | Vertical high-motion live-action film + bold yellow drama hardsub erasure & render |
| `l1_s01_knowledge_25seg` | knowledge / `16:9` | 310.4s / 25 segs / 1 spk | Longform knowledge consistency across 25 segments |
| `l1_s03_fast_paced_explainer` | knowledge / `16:9` | 127.2s / 15 segs / 1 spk | `1.22x` fast-paced speech testing translation compression & time-stretching |
| `l1_s04_drama_4spk_overlap` | drama / `9:16` | 41.3s / 8 segs / 4 spks | 4-speaker short drama with `-0.45s` rapid turn overlaps & 4-way diarization |
| `l1_s06_heavy_electronic_bgm` | drama / `9:16` | 129.1s / 12 segs / 1 spk | `-6 dB` heavy electronic BGM stress-testing separation limits |
| `l1_s07_noisy_reverb_speech` | mixed / `9:16` | 174.9s / 15 segs / 1 spk | 3-tap room reverb + `+8 dB` outdoor pink noise (no-dereverb physical boundary) |
| `l1_s08_hardsub_face_logo` | knowledge / `16:9` | 106.7s / 10 segs / 1 spk | Close-up speaker + persistent channel logo (zero-FP logo preservation) |
| `l1_s09_drama_title_and_subs` | drama / `9:16` | 115.3s / 10 segs / 1 spk | Dark scene with top episode title + corner logo + bottom subtitles simultaneously |
| `l1_s10_longform_5min` | knowledge / `16:9` | 331.0s / 30 segs / 1 spk | 5.5-minute continuous memory & A/V drift stability test |
| `l2_s04_alimeeting_real` | drama / `audio` | 97.5s / 10 segs / 4 spks | Real AliMeeting 8-meter far-field 4-speaker conference (`fetch-l2 -s alimeeting_eval`) |
| `tc06_real_short_bovtext` *(optional)* | mixed / `9:16` | On-demand import | Import OpenDataLab BOVText via `ovd bench import bovtext <dir>` |
| `tc07_real_production_gold` *(private)* | mixed / `9:16` | User-supplied | Private slot (gitignored) for proprietary pre-release acceptance footage |

Inspect local benchmark readiness and dataset stats:

```bash
uv run ovd bench list
uv run ovd bench stats
```

---

## Reproducing Benchmarks

### 1. Linting & Offline Unit Tests (Zero Network, ~3s)

```bash
uv run ruff check src tests
uv run pytest
# Expected: 48 passed
```

### 2. Offline Smoke Check (No Downloads or API Keys Required)

```bash
uv run ovd bench init-smoke
uv run ovd bench run -c tc00_smoke -a ingest
```

### 3. Download Benchmark Datasets

```bash
# Quick start: L0 core 4 cases (~40 MB, includes full 8-atom GT case tc02)
uv run ovd bench fetch --tier L0

# Full dev regression suite: L1 (12 cases, ~1.5 GB)
uv run ovd bench fetch --tier L1

# Optional: L2 authoritative Chinese pools (specify -s or omit to fetch all 6)
uv run ovd bench fetch-l2 -s ch_sims -s alimeeting_eval
```

### 4. Per-Atom Benchmarks & Provider A/B Comparison

Every `ovd bench run` saves `report.md` and `summary.json` under `benchmarks/reports/<timestamp>_<git_sha>/`. Pass `--baseline <prev summary.json>` to generate a metric-by-metric regression diff table:

```bash
# Atom 02 Vocal/BGM separation (--separator-provider bs_roformer | mel_band_roformer | htdemucs)
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -c tc03_drama_dialogue_overlap -c l1_s06_heavy_electronic_bgm -a separate

# Atom 03 ASR + Multi-speaker diarization (--asr-provider qwen3_asr | mlx_whisper)
uv run ovd bench run -c tc01_knowledge_clean -c tc03_drama_dialogue_overlap -c l1_s04_drama_4spk_overlap -a transcribe

# Atom 04 Translation + cross-family GEMBA-MQM judge (requires OVD_LLM_API_KEY & OVD_JUDGE_LLM_MODEL)
uv run ovd bench run -c tc01_knowledge_clean -c tc02_knowledge_bgm_codeswitch -c tc03_drama_dialogue_overlap -c tc04_drama_high_emotion -a translate --llm-judge

# Atom 05 Zero-shot voice cloning + round-trip WER & WeSpeaker cross-lingual SIM
uv run ovd bench run -c tc01_knowledge_clean -c tc02_knowledge_bgm_codeswitch -c tc03_drama_dialogue_overlap -a dub

# Atom 06 Alignment, time-stretch, BGM ducking & EBU R128 mastering
uv run ovd bench run -c tc01_knowledge_clean -c tc02_knowledge_bgm_codeswitch -a mix

# Atom 07A/B Hard-subtitle detection & erasure (corner logo, top title, 9:16 dynamic motion)
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -c tc05_drama_dynamic_hardsub -c l1_s08_hardsub_face_logo -c l1_s09_drama_title_and_subs -a detect_subs -a erase
# Optional Apple Silicon GPU cinema-grade ProPainter mode:
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -c tc05_drama_dynamic_hardsub -a detect_subs -a erase --erase-provider propainter_mps
```

### 5. Full 8-Atom End-to-End Reproduction (`01 → 08`)

```bash
# Full 8-atom E2E benchmark on 16:9 knowledge case tc02
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch \
  -a ingest -a separate -a transcribe -a translate -a dub -a mix -a detect_subs -a erase -a render

# 9:16 vertical short-drama subtitle localization pipeline (translate + detect + erase + render)
uv run ovd bench run -c tc05_drama_dynamic_hardsub \
  -a ingest -a translate -a detect_subs -a erase -a render

# Compare against a previous run with regression diff
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -a separate \
  --baseline benchmarks/reports/<prev_run>/summary.json
```

---

## Measured Benchmark Results

### 1. Per-Atom & Multi-Scenario Baseline (Apple M2 16GB)

All figures below are real measurements on **Apple M2 (16 GB unified memory) + macOS + default local configuration** (non-estimated):

| Atom / Stage | Test Cases | Key Measured Metrics | Status |
| :--- | :--- | :--- | :---: |
| **01 Ingest** | All 15 cases | 15/15 A/V duration drift `<= 33 ms`, exact 48k/16k WAV alignment | `PASS` |
| **02 Separate** (`BS-RoFormer` MLX) | `tc02` / `tc03` / `l1_s06` (`-6 dB` electronic BGM) | Vocals `SI-SDR 23.18–25.83 dB`, BGM vocal bleed removal `> 99.998%`, ~`1.5x RT` | `PASS` |
| **03 Transcribe** (`Qwen3-ASR-1.7B` + Pyannote/WeSpeaker) | `tc03` (3 spks) / `l1_s04` (4-spk overlap) | ZH `CER 1.55%–1.92%`, `DER 4.87%–5.17%`, speaker confusion `0.00%–0.07%`, `100%` exact speaker count | `PASS` |
| **04 Translate** (`DeepSeek` + cross-family `Kimi-K3` judge) | 6 knowledge + drama cases | 6/6 cross-family `GEMBA-MQM 84.0–94.0`, `0%` over-speed lines (`<= 1.233x`), `100%` glossary hit, `chrF 56.9–65.3`, total cost `¥0.0227` | `PASS` |
| **05 Dub** (`Qwen3-TTS-1.7B-8bit` x-vector) | `tc01` / `tc02` / `tc03` (3 spks) / `tc04` | Round-trip EN `WER 0.0%–2.5%`, cross-lingual `SIM 0.671–0.728`, zero noise bleed | `PASS` |
| **06 Mix** (`librubberband` + EBU R128) | `tc01` / `tc02` 6-atom chain | Loudness `-14.00 ~ -14.05 LUFS`, peak `<= -1.15 dBFS`, `0` overlaps, only `1.00–1.10x` speed-up after pause borrowing | `PASS` |
| **07A Detect Subs** (`RapidOCR` + distractor filter) | `tc02` / `tc05` / `l1_s08` / `l1_s09` | 4/4 `F1 = 1.000`, `IoU 0.716–0.722`, logo/title `FP = 0.0%`, `OCR CER 0.0%–4.21%` | `PASS` |
| **07B Erase** (`OpenCVFastSubEraser`) | `tc02` / `tc05` / `l1_s08` / `l1_s09` | 4/4 non-mask `PSNR 42.73–45.63 dB` (lossless logos/titles), flicker `0.882–0.995`; dynamic mask-interior Telea `PSNR 18.8–19.7 dB` (`WARN`, clean under new subs) | `PASS / WARN` |
| **08 Render + Full 8-Atom E2E** | `tc02` (`16:9` 53.7s full chain) | Total elapsed **`198.7 s`**, API cost **`¥0.0030`**, `1280×720`, A/V drift **`0.0 ms`**, `0` overlaps, `0` over-lines | `PASS` |
| **9:16 Vertical Drama Sub Localization** | `tc05` (`9:16` 43.8s `04→07→08`) | Total elapsed **`40.3 s`**, API cost **`¥0.0018`**, `720×1280`, A/V drift **`11.7 ms`**, `0` overlaps, `0` over-lines | `PASS` |

### 2. Full 8-Atom L0 End-to-End Reproduction & Visual Analysis (Apple M4 16GB)

Measured continuously across all 4 L0 end-to-end video cases on **Apple M4 (16 GB unified memory) + macOS** with full external-drive cache isolation (`01_ingest → 02_separate → 03_transcribe(Pyannote 3.1) → 04_translate(DeepSeek-V4.1-Flash + GPT-6.2-Astra cross-family judge) → 05_dub(Qwen3-TTS + round-trip WER & WeSpeaker SIM) → 06_mix → 07A_detect_subs → 07B_erase → 08_render`, Run ID `20261201_135554_03f297f`, warm cache):

![OpenVividDub Apple M4 16GB L0 Full 8-Atom Benchmark Dashboard](docs/assets/benchmark_m4_l0_dashboard_en.png)

#### L0 4-Case Core Metrics Summary

| Case ID (Aspect / Dur) | 02 Vocals SI-SDR | 03 CER / DER | 04 Cross-Family MQM | 05 Round-Trip WER / SIM | 06 Loudness / Speed | 07 Detect F1 / Non-Mask PSNR / VMAF | 08 A/V Drift | Total Time (RTF) | API Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tc01_knowledge_clean`** (`16:9` · 39.2s · 1 spk) | `23.47 dB` (`PASS`) | `7.89%`* (`FAIL`) / — | **`88.0`** (`PASS`) | `1.56%` / `0.536` | `-14.08 LUFS` / `1.00x` | No hardsub (`PASS`) | **`0.0 ms`** | `282.0 s` (`7.2x`) | `¥0.0037` |
| **`tc02_knowledge_bgm_codeswitch`** (`16:9` · 53.7s · 1 spk) | `23.32 dB` (`PASS`) | **`1.85%`** (`PASS`) / — | **`88.0`** (`PASS`) | `1.51%` / `0.618` | `-14.04 LUFS` / `1.14x` | `F1 1.00` (`FP 0%`) / `45.43 dB` / `84.05` | **`0.0 ms`** | `302.7 s` (`5.6x`) | `¥0.0028` |
| **`tc03_drama_dialogue_overlap`** (`9:16` · 51.7s · 3 spks) | **`25.10 dB`** (`PASS`) | **`1.92%`** / **`4.49%`** (`3/3`) | **`86.0`** (`PASS`) | `4.64%` / `0.650` | `-14.01 LUFS` / `1.49x` | No hardsub (`PASS`) | **`0.0 ms`** | `223.4 s` (`4.3x`) | `¥0.0056` |
| **`tc05_drama_dynamic_hardsub`** (`9:16` · 43.8s · 1 spk) | `22.41 dB` (`PASS`) | **`0.00%`** (`PASS`) / — | `77.0`** (`WARN`) | `2.38%` / `0.590` | `-14.15 LUFS` / `1.36x` | `F1 1.00` (`FP 0%`) / `45.62 dB` / `87.33` | **`0.0 ms`** | `194.9 s` (`4.5x`) | `¥0.0033` |

> \* `tc01` apparent `7.89%` CER stems from Chinese spoken-numeral ITN (`两千`/`第一千` vs GT Arabic `2000`/`1000`) and rare foreign painter transliteration homophones (`ASR-01 / ASR-02`). \*\* `tc05` achieved `0.00%` character error, but a mid-word pause split ("国外" across two adjacent VAD segments) caused a downstream segment-level mistranslation (`ASR-06`).

```mermaid
xychart-beta
    title "Mean Per-Stage Latency on Apple M4 16GB (4 L0 Videos, Seconds)"
    x-axis ["01 Ingest", "02 Separate", "03 Transcribe", "04 Translate", "05 Dub", "06 Mix", "07A Detect", "07B Erase", "08 Render"]
    y-axis "Mean Latency (sec)" 0 --> 70
    bar [0.37, 54.44, 64.12, 14.64, 56.78, 0.97, 41.00, 15.35, 3.09]
```

#### Key Engineering Conclusions

1. **Reliable E2E Output at Ultra-Low Cost**: All 4 videos (`188.3 s` total across `16:9` explainers and `9:16` multi-speaker/motion dramas) rendered cleanly to `final_dubbed.mp4` on Apple M4 16GB with **`0.0 ms` A/V drift (4/4)**, **zero subtitle overlaps/overflows**, **EBU R128 loudness locked to `-14.01 ~ -14.15 LUFS`**, and a combined API cost of just **`¥0.0154`** (`~¥0.0039/video`).
2. **Strong Local MLX & OCR Accuracy**:
   - **Separation (`BS-RoFormer` MLX)**: `22.41–25.10 dB` vocal SI-SDR across all 4 cases (well above the `12–13 dB` threshold), plus `12.26 dB` BGM SI-SDR on 3-speaker drama `tc03`.
   - **Multi-Speaker Diarization (`Pyannote 3.1` MPS + `WeSpeaker`)**: `4.49%` DER, `0.55%` speaker confusion, and **`3/3` (100%) exact speaker count** on overlapping 3-speaker dialogue (`tc03`), with `0.00%–1.92%` CER on standard speech.
   - **Hard-Subtitle Detection & Logo Preservation (`RapidOCR`)**: **`F1 = 1.000`**, `OCR CER = 0.0%`, **`0.0%` corner-logo false positives**, and `45.43–45.62 dB` non-mask PSNR on both `tc02` and `tc05`.
   - **Dubbing Intelligibility (`Qwen3-TTS` MLX)**: 4/4 round-trip English `ASR WER` within `1.51%–4.64%` (`PASS`), with zero dead segments or clipping.
3. **Latency Bottlenecks**: Full 8-atom warm-cache runtime averages `4.3x–7.2x` real-time on M4 16GB, dominated by `03 Transcribe` (`64.1 s` avg), `05 Dub` (`56.8 s`), `02 Separate` (`54.4 s`), and `16:9` `07A Detect` (`67–73 s`), whereas FFmpeg ingest + mix + VideoToolbox render combined take only `~4.4 s/video`. Using `--solution dub` for subtitle-free videos or bypassing separation on dry narration yields major speedups.
4. **3 Real-World E2E Boundaries Exposed**:
   - **Upstream Mid-Word Segmentation Coupling (`ASR-06`)**: Even at `0.00%` CER on `tc05`, splitting a 2-character word ("国外") across a pause boundary degraded downstream translation (`MQM 77.0`); adding short-fragment punctuation-aware merging between Atoms `03 → 04` is the top next improvement.
   - **Live E2E Reference Cloning & Duration Variance (`DUB-01 / DUB-02`)**: Cloning from live separated/diarized references produced `0.536–0.650` cross-lingual SIM and `1.60–2.24x` P95 raw duration ratios on short drama lines (compressed via Atom 06 pause borrowing to `1.00–1.49x` with zero overlaps); commercial high-emotion short dramas benefit from cloud TTS with explicit `emotion` and `speed` controls.
   - **Proxy PII Redaction & Numeral ITN (`TRN-01 / ASR-01`)**: Third-party relay gateways transparently mask Chinese personal names (`乔宝云` on `tc03`), reinforcing direct official LLM endpoints for production dramas.

### 3. Real-World 5-Minute 720p Science Documentary Test (Apple M4 16GB)

Validated end-to-end on a real `1280×720` @ 30fps, `300.1 s` Chinese science explainer (opening title card, background music, and bottom Chinese hardsubs) using one-command bilingual full localization (`ovd run input_5min.mp4 --solution full --category knowledge --bilingual`):

- **Runtime & Cost**: Full 8-atom pipeline completed in **`909.5 s` (`3.03x RT`)** for **`¥0.0193`** total LLM API cost (`01 Ingest 0.6s`, `02 Separate 208.7s`, `03 Transcribe 78.8s`, `04 Translate 36.0s`, `05 Dub 166.4s`, `06 Mix 3.1s`, `07A Detect 309.9s`, `07B Erase 83.3s`, `08 Render 20.8s`).
- **Quality Verification**: Cleanly transcribed & translated **43 segments** (`0` empty/residual CJK, `100%` glossary compliance) with zero-shot cloning of the narrator (`0` dead clips, `0.0` clipping); detected & erased **121 hardcoded subtitles** while automatically protecting **31 title/scene regions**; mastered to **`-14.09 LUFS`** (`-1.15 dBFS` peak, `0` overlaps, max speed-up only **`1.055x`** after pause borrowing); rendered bilingual MP4 with **`0.0 ms` A/V drift**, `0` overlaps, and `0` line overflows.

---

## Known Boundaries & Commercial Upgrades

We transparently document the physical and modeling limits of the default free local engines (full tracker in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)):

1. **High-Emotion Short-Drama Dubbing (`DUB-01 / DUB-02`)**: Local `Qwen3-TTS-1.7B` (x-vector) excels on knowledge explainers and normal dialogue at zero cost, but lacks per-line emotion tags and native `speed` control. For commercial short dramas (shouting, crying, rapid-fire banter), plug **MiniMax Speech-2.6-HD** or **Fish Audio S1** into `DUBBER_REGISTRY`.
2. **Hard-Subtitle Erasure Quality vs. Speed (`ERS-01`)**: Atom 07 now ships three local tiers — `fast_opencv` (fastest CPU Telea), `lama_mps` (default balanced Metal GPU ROI Big-LaMa, Apache-2.0, eliminates Telea bowtie smears), and `propainter_mps` (`--mode clean` / `--erase-mode clean`, pure-MPS ROI ProPainter, raises `tc02`/`tc05` `VMAF` to **`89.97` / `92.38` (`PASS`)** and `Mask PSNR` by **`+4.86 ~ +6.04 dB`**). On macOS, `apple_vision` ANE OCR speeds up 07A by **3.3×–5.1×** on real 720p video while eliminating PPT/cover false positives. Note that ProPainter runtime weights are governed by NTU S-Lab License 1.0 (non-commercial); for commercial batch workloads at cloud GPU speed, wire Modal / Alibaba Cloud IMS into `SUB_ERASER_REGISTRY`.
3. **LLM Translation Gateway (`TRN-01`)**: Some third-party API relays silently mask Chinese person names as PII, leaving raw Chinese characters in English output. Prefer direct DeepSeek / OpenAI / Moonshot endpoints in production.
4. **Severe Room Reverb & Outdoor Noise (`SEP-01`)**: Music separator `BS-RoFormer` does not perform dereverberation; harsh far-field recordings (`l1_s07`, `l2_s04`) benefit from an optional second-stage dereverb/denoise model.

---

## Project Structure

```text
OpenVividDub/
├── src/open_vivid_dub/
│   ├── atoms/          # Standalone atomic stages (ingest, fetch, separate, transcribe, translate, dub, mix, erase, render, publish)
│   ├── providers/      # Hot-swappable provider registries (FETCHER_REGISTRY, BS-RoFormer, Qwen3-ASR/TTS, OpenAI-Compat, Apple Vision/RapidOCR, LaMa/ProPainter MPS)
│   ├── publishers/     # Platform publishing preflight checks (YouTube)
│   ├── server/         # Local Web Studio FastAPI backend, HTTP Range media streamer & isolated worker queue
│   ├── schemas/        # Strict Pydantic stage contracts & evaluation schemas
│   ├── evals/          # 8-dimensional automated evaluators (SI-SDR, CER/DER, chrF/MQM, WER/SIM, LUFS, PSNR/VMAF)
│   ├── bench/          # L0/L1/L2 dataset fetchers, OpenDataLab importers, runner & Markdown/Diff reporter
│   ├── pipeline.py     # 3-solution end-to-end orchestrator (full / dub / sub) with resume & progress events
│   ├── media_tools.py  # ffmpeg-full / ffprobe & OVD_FFMPEG_BIN resolution
│   └── cli.py          # Unified `ovd` CLI entrypoint (including `ovd ui`)
├── web/                # Local-first Web Studio UI frontend (React 19 + TypeScript + Vite + Tailwind CSS)
├── ovd-ui.sh           # Background Studio UI launcher script (start / stop / restart / status / logs)
├── benchmarks/cases/   # 17 declarative case configs & thresholds (case.yaml, zero large binaries)
├── tests/              # Offline unit tests covering all atoms, remote fetchers, server API, and evaluators
├── docs/
│   ├── KNOWN_ISSUES.md # Transparent issue log, empirical measurements & upgrade roadmap
│   └── assets/         # Benchmark dashboard charts (EN & ZH) & Studio UI screenshots
├── README.md           # English documentation (default)
├── README_ZH.md        # Simplified Chinese documentation (简体中文)
├── .env.example        # Environment variable template
├── pyproject.toml      # Metadata, dependencies & optional extras
└── LICENSE             # Apache License 2.0
```

---

## License & Acknowledgments

OpenVividDub is released under the [Apache License 2.0](LICENSE).

We gratefully acknowledge the open-source projects and public datasets that make this project possible:

- **Audio & Speech**: [BS-RoFormer](https://github.com/ZFTurbo/Music-Source-Separation-Training) / `mlx-audio-separator`, [Qwen3-ASR & Qwen3-TTS](https://github.com/QwenLM) / `mlx-audio`, [pyannote-audio](https://github.com/pyannote/pyannote-audio), [WeSpeaker](https://github.com/wenet-e2e/wespeaker), [FFmpeg & Rubber Band](https://ffmpeg.org/)
- **Vision, OCR & Video Inpainting**: [Apple Vision](https://developer.apple.com/documentation/vision), [RapidOCR](https://github.com/RapidAI/RapidOCR), [OpenCV](https://opencv.org/), [LaMa](https://github.com/advimman/lama) (Apache-2.0), [ProPainter](https://github.com/sczhou/ProPainter) (optional runtime-cached weights under S-Lab License 1.0, non-commercial)
- **Open Benchmark Datasets**: Google FLEURS, ByteDance Seed-TTS-Eval, AliMeeting, CH-SIMS, M3ED, TencentARC/VTLayout, Blender Foundation *Tears of Steel* (CC-BY 3.0)
