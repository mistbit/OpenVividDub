# OpenVividDub

**模块化、基准评测驱动的开源 AI 视频出海本地化引擎**——覆盖人声/BGM 分离、中文语音转写与多人声纹聚类、上下文与时长感知口语翻译、零样本跨语种音色克隆配音、保共振峰变速混音、智能硬字幕检测与擦除，以及分辨率自适应字幕压制。

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20|%203.12-3776AB.svg)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-MLX%20Optimized-000000.svg)](#环境要求与构建安装)

> 🌐 [English](README.md) | **简体中文**

OpenVividDub 面向 **中文 → 英文（`zh → en`）** 知识科普（`16:9`）与竖屏短剧（`9:16`）出海场景设计，核心理念是 **“先建自动化评测基准，再逐个原子验证，最后按方案自由组装”**：

- **8 大可独立运行的原子能力**：每个环节通过严格的 Pydantic Schema 契约解耦，既可单步 CLI / Python SDK 调用，也可一键串联成片。
- **本地优先 Web Studio 界面（`ovd ui`）**：简约高级的 Apple / Google 风格 React + FastAPI 工作台，支持项目画廊、B 站/远程链接嗅探（`ovd fetch`）、9 步流水线进度条、音画多轨盲听对比（原片 / 去字底片 / 最终成片 + 原声 / 人声 / BGM / 混音配音）、所见即所得字幕排版预览、逐句校对与**单句/批量局部重配音**，并通过隔离单机串行子进程保护 16 GB 统一内存。
- **3 套开箱即用的端到端方案**：`full`（配音 + 字幕全本地化）、`dub`（仅音色克隆配音）、`sub`（仅硬字幕擦除 + 新字幕压制）。
- **Apple Silicon 本地优先 + 插件热插拔**：8 个步骤中 7 个默认纯本地 MLX / FFmpeg 运行（零按量付费），仅翻译步骤调用低成本 OpenAI 兼容 LLM API（实测 54 秒视频总 API 费用约 **¥0.003**）；同时预留 `ProviderRegistry`，支持无缝接入商业 TTS（MiniMax / Fish Audio）或云端神经擦除。
- **全自动 8 维基准评测体系**：内置 `L0` 离线冒烟、`L1` 14 套多场景真值用例与 `L2` 35+ 小时开源中文数据池，一键跑出 SI-SDR、CER、DER、GEMBA-MQM、跨语种 SIM、LUFS、非字幕区 PSNR、VMAF 及 `--baseline` 回归 Diff 报告。

---

## 目录

- [架构总览与 8 大原子能力](#架构总览与-8-大原子能力)
- [Web Studio 界面工作台（`ovd ui`）](#web-studio-界面工作台ovd-ui)
- [环境要求与构建安装](#环境要求与构建安装)
- [快速上手（Quickstart）](#快速上手quickstart)
  - [生成平台发布包](#生成平台发布包)
- [基准测试集体系（Benchmark Suite）](#基准测试集体系benchmark-suite)
- [完整复现指南（Reproducing Benchmarks）](#完整复现指南reproducing-benchmarks)
- [实测基准结果（Apple M2 16GB）](#实测基准结果apple-m2-16gb)
- [已知边界与商业升级建议](#已知边界与商业升级建议)
- [项目结构](#项目结构)
- [开源协议与致谢](#开源协议与致谢)

---

## 架构总览与 8 大原子能力

```mermaid
flowchart LR
    A["01 Ingest<br/>视频探针 + 48k/16k 抽轨"] --> B["02 Separate<br/>BS-RoFormer MLX 人声/BGM分离"]
    B --> C["03 Transcribe<br/>Qwen3-ASR + Pyannote/WeSpeaker"]
    C --> D["04 Translate<br/>全局译制圣经 + 时长预算翻译"]
    D --> E["05 Dub<br/>Qwen3-TTS MLX 零样本克隆"]
    E --> F["06 Mix<br/>借位对齐 + Rubberband + -14 LUFS"]
    B -. "纯 BGM 轨" .-> F
    A --> G["07A Detect Subs<br/>Apple Vision ANE / RapidOCR + 字幕带先验"]
    G --> H["07B Erase<br/>静帧借位 + ROI-LaMa / ProPainter MPS"]
    F --> I["08 Render<br/>自适应 ASS/SRT + VideoToolbox"]
    H --> I
```

### 8 原子契约与默认引擎

| 原子 | CLI 子命令 | 默认本地引擎 | 核心输出物 | 自动化验收指标 |
| :--- | :--- | :--- | :--- | :--- |
| **01 Ingest** | `ovd ingest` *(+ `ovd fetch`)* | `ffprobe` / `ffmpeg` / `FETCHER_REGISTRY`（`bilibili`）+ `yt-dlp` | `media_info.json`, `audio_48k.wav`, `audio_16k.wav` | 48kHz/16kHz 校验、音画时长漂移 `<= 50 ms` |
| **02 Separate** | `ovd separate` | `BS-RoFormer` (MLX, `overlap=8`) | `vocals.wav`, `bgm.wav` | `vocals/bgm SI-SDR`、BGM 人声残余泄漏率 |
| **03 Transcribe** | `ovd transcribe` | `Qwen3-ASR-1.7B-8bit` + `ForcedAligner-0.6B` + Pyannote 3.1 + WeSpeaker | `transcript.json`, `speaker_refs/*.wav` | `CER`、`DER`、说话人混淆率、精确说话人数 |
| **04 Translate** | `ovd translate` | `OpenAICompatTranslator`（DeepSeek / OpenAI / Moonshot 等） | `translation_<lang>.json`（含全局译制圣经 + 术语表） | `chrF`、语速比 `<= 1.25x`、术语命中率、跨家族 `GEMBA-MQM` |
| **05 Dub** | `ovd dub` | `Qwen3-TTS-12Hz-1.7B-Base-8bit` (MLX x-vector) | `dub_manifest.json`, `segments/*.wav` | 回环英文 `ASR WER`、WeSpeaker 跨语种 `SIM`、时长比 |
| **06 Mix** | `ovd mix` | 静音借位排程 + `ffmpeg-full` `librubberband` + EBU R128 | `dubbed_audio_48k.wav`, `aligned_<lang>.json` | 零重叠（`overlap=0`）、`-14.0 LUFS`、真峰值 `<= -1.0 dBFS` |
| **07A/B Erase** | `ovd detect-subs` / `ovd erase` | `auto`（macOS `apple_vision` ANE / `rapidocr`，两阶段字幕带先验 + 逐行紧凑掩码）+ `lama_mps`（可选 `fast_opencv` / `propainter_mps`） | `subtitle_masks.json`, `clean_video.mp4` | 检出 `F1`/`IoU`、角标误报率 `FP`、非字幕区 `PSNR`、`VMAF`、时域闪烁 |
| **08 Render** | `ovd render` | 自适应 `PlayRes` ASS/SRT 生成 + `h264_videotoolbox`（自动回退 `libx264`） | `final_dubbed.mp4`, `subtitles_<lang>.ass`, `subtitles_<lang>.srt` | 分辨率一致性、音画漂移 `<= 50 ms`、零字幕重叠、零超行 |

### 三套端到端方案（`ovd run --solution`）

| 方案模式 | 执行步骤 | 适用场景 |
| :--- | :--- | :--- |
| **`full`**（默认） | `01 → 02 → 03 → 04 → 05 → 06 → 07A → 07B → 08` | 视频全链路本地化：替换原声配音 + 擦除原硬字幕 + 压制新英文字幕（或双语字幕） |
| **`dub`** | `01 → 02 → 03 → 04 → 05 → 06 → 08` | 仅做音色克隆配音与混音母带，保留原画面无字幕压制 |
| **`sub`** | `01 → 02 → 03 → 04 → 07A → 07B → 08` | 保留原中文语音与 BGM，仅擦除中文硬字幕并压制英文/双语字幕 |

---

## Web Studio 界面工作台（`ovd ui`）

OpenVividDub 内置**本地优先的 Web Studio 图形工作台**（`FastAPI` + `React 19` + `TypeScript` + `Tailwind CSS`，支持浅色 / 深色 / 跟随系统外观），专为人工审校与局部返工打造，改词重配无需整片重跑：

![OpenVividDub Studio 精修工作台](docs/assets/studio_workbench.png)

<details>
<summary>展开查看项目画廊首页截图</summary>

![OpenVividDub Studio 项目画廊首页](docs/assets/studio_home.png)

</details>

### 核心界面能力

- **本机零拷贝导入 & 远程视频嗅探（`ovd fetch`）**：支持 macOS 原生 Finder 零拷贝选取大视频（不重复占用磁盘）或拖拽上传；粘贴 B 站 / 视频链接可实时嗅探封面、登录态（大会员 / 已登录 / 游客 480P）、分 P、画质与编码。
- **关键节点暂停审校 & 局部增量重配音**：默认支持在 `04 翻译` 完成后自动暂停，逐句校对原文/译文、管理全局术语表与说话人备注名；修改任意 1 句或多句译文后可一键**仅重配已改句**（只加载一次本地 MLX 音色克隆模型），自动重混并复用 `07B` 已擦除洁净底片快速出片。
- **多轨音画盲听对比 & 实时字幕排版预览**：视频预览区支持无缝切换画面源（`原片` / `去字底片` / `最终成片`）与同步监听音轨（`随画面` / `原声` / `人声` / `BGM` / `配音混音`），调整字号、边距、中英双语与半透明底框时实时所见即所得预览。
- **16 GB 内存友好的单机串行调度队列**：重型 MLX / PyTorch 阶段在独立短生命周期子进程中串行执行，支持 SSE 实时进度/日志流与随时中止并彻底释放统一内存；自动发现并兼容 `work/` 下既有 CLI 产出项目。

### 构建与启动 Studio UI

```bash
# 1. 安装后端 UI 依赖（FastAPI + Uvicorn）
uv sync --extra ui

# 2. 构建前端静态产物（首次运行需 Node 20+ 与 pnpm）
cd web && pnpm install && pnpm build && cd ..

# 3. 使用内置后台服务脚本管理启停（推荐）
./ovd-ui.sh start --open   # 后台启动、健康检查就绪后自动打开浏览器
./ovd-ui.sh status         # 查看运行状态、PID、访问地址与日志路径
./ovd-ui.sh restart        # 优雅重启（加 --build 可顺带重新构建前端）
./ovd-ui.sh stop           # 优雅停止服务
./ovd-ui.sh logs -f        # 实时查看服务日志

# 或直接在前台运行：
uv run ovd ui
```

前端热更新开发模式：

```bash
# 终端 1：启动 FastAPI 纯接口模式（端口 8765）
uv run ovd ui --dev

# 终端 2：启动 Vite 热更新开发服务（端口 5173，自动代理 /api）
cd web && pnpm dev
```

---

## 环境要求与构建安装

### 1. 系统与硬件要求

- **推荐环境**：macOS Apple Silicon（M1 / M2 / M3 / M4），**16 GB+ 统一内存**（8bit MLX 模型可在 16 GB 机器流畅运行全链路）。
- **Python**：`3.11` 或 `3.12`（暂不支持 3.13+，见 [pyproject.toml](pyproject.toml)）。
- **包管理器**：[uv](https://docs.astral.sh/uv/)（`>= 0.5`）。
- **磁盘空间**：基础模型缓存约 `6–8 GB`；若下载完整 `L2` 基准数据池额外需要约 `7 GB`。

### 2. 安装 `ffmpeg-full`（关键依赖）

标准版 Homebrew `ffmpeg` 缺少 `librubberband`（保共振峰无损变速）、`libass`（ASS 矢量字幕渲染）或 `libvmaf`（擦除画质评测）。macOS 请务必安装 **`ffmpeg-full`**：

```bash
brew install ffmpeg-full
```

> OpenVividDub 的 [media_tools.py](src/open_vivid_dub/media_tools.py) 会自动优先探测 `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`（Apple Silicon）或 `/usr/local/opt/ffmpeg-full/bin/ffmpeg`（Intel），无需覆盖系统 `PATH`；也可通过 `OVD_FFMPEG_BIN` / `OVD_FFPROBE_BIN` 显式指定。

### 3. 克隆仓库并安装 Python 依赖

```bash
git clone https://github.com/mistbit/OpenVividDub.git
cd OpenVividDub

# 全量安装（包含全部 8 原子本地 MLX 引擎、评测指标与开发测试工具）
uv sync --all-extras
```

> **外置磁盘 / 零系统盘占用提示**：如需将所有 Python 依赖、模型权重（`~7.6 GB`）与便携版 `ffmpeg` 全部隔离在项目目录内（不写入系统盘 `~/.cache` 或 `/tmp`），可设置以下环境变量：
> ```bash
> export UV_CACHE_DIR="$PWD/.cache/uv"
> export HF_HOME="$PWD/.cache/huggingface"
> export AUDIO_SEPARATOR_MODEL_DIR="$PWD/.cache/audio-separator/models"
> export TORCH_HOME="$PWD/.cache/torch"
> export TMPDIR="$PWD/.cache/tmp"
> # 如使用便携版静态 ffmpeg，还可显式指定二进制路径：
> export OVD_FFMPEG_BIN="$PWD/.tools/bin/ffmpeg"
> export OVD_FFPROBE_BIN="$PWD/.tools/bin/ffprobe"
> ```

如果只需要部分原子能力，可按需安装可选依赖组（extras）：

```bash
# 例如：仅安装核心框架 + 翻译 + 字幕擦除 + 测试工具
uv sync --extra translate --extra erase --extra dev

# 可用 extras 一览：
#   separate   — mlx-audio-separator, torch
#   transcribe — mlx-audio, mlx-whisper, pyannote-audio, opencc
#   translate  — openai SDK
#   dub-local  — mlx-audio (Qwen3-TTS MLX)
#   dub-cloud  — httpx
#   erase        — rapidocr-onnxruntime, opencv-python-headless
#   erase-neural — torch, rapidocr-onnxruntime, opencv-python-headless（LaMa / ProPainter MPS）
#   eval       — numpy, scipy, jiwer, pyloudnorm, httpx
#   ui         — fastapi, uvicorn, python-multipart（本地 Web Studio 界面）
#   dev        — pytest, ruff
```

### 4. 配置环境变量（`.env`）与 HuggingFace 授权

```bash
cp .env.example .env
```

按需填写 `.env` 中两项核心配置（其余云端 Key 均为可选）：

1. **翻译 LLM（Atom 04 必需）**：任意 OpenAI 兼容接口（推荐直连 DeepSeek / OpenAI / Moonshot 官方 API，避免第三方 PII 脱敏中转破坏中文人名）：
   ```dotenv
   OVD_LLM_BASE_URL=https://api.deepseek.com/v1
   OVD_LLM_MODEL=deepseek-chat
   OVD_LLM_API_KEY=your_api_key_here
   # 可选：跨家族 GEMBA-MQM 评测裁判模型（避免同家族自评偏差）
   OVD_JUDGE_LLM_MODEL=
   ```
2. **本地多说话人聚类（Atom 03 `diarize=True` 及 Atom 05 声纹评测需要，完全免费）**：
   - 登录 HuggingFace，前往 [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) 与 [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) 点击免费同意模型使用条款；
   - 在 HuggingFace Settings 生成 Read Token，填入 `.env` 的 `HF_TOKEN=...`；
   - 国内网络环境可同时导出 `export HF_ENDPOINT=https://hf-mirror.com` 加速模型与基准数据拉取。

### 5. 运行环境自检

```bash
uv run ovd doctor
```

确认 `ffmpeg` 已解析至 `ffmpeg-full`，且 `rubberband`、`ass`、`libvmaf`、`h264_videotoolbox` 以及所需 Python 依赖和 Key 均显示就绪即可开始运行。

---

## 快速上手（Quickstart）

### 方式 A：一键端到端本地化（`ovd run`）

```bash
# 1. 16:9 知识科普视频全本地化（配音 + 擦除原硬字幕 + 压制英文字幕）
uv run ovd run path/to/knowledge_video.mp4 \
  --solution full \
  --category knowledge \
  --output work/demo_knowledge

# 2. 9:16 竖屏短剧全本地化（开启半透明底框遮挡擦除区，观感更佳）
uv run ovd run path/to/drama_ep01.mp4 \
  --solution full \
  --category drama \
  --box-backdrop \
  --output work/demo_drama

# 3. 仅做字幕本地化（保留原中文语音，输出中英双语字幕）
uv run ovd run path/to/video.mp4 \
  --solution sub \
  --bilingual \
  --output work/demo_bilingual

# 4. 仅做零样本配音（不改画面、不烧录字幕）
uv run ovd run path/to/video.mp4 \
  --solution dub \
  --output work/demo_dub_only

# 5. 断点续跑 + 纯口播跳过分离 + 自定义术语表与目标码率
uv run ovd run path/to/video.mp4 \
  --solution full \
  --resume \
  --skip-separate \
  --glossary glossary.yaml \
  --bitrate 2500k \
  --output work/demo_resumed
```

> `source` 参数同时支持本地视频文件与 `yt-dlp` 支持的公开视频 URL。产物按阶段保存在 `output/01_ingest` … `output/08_render`，最终成片位于 `output/08_render/final_dubbed.mp4`，完整执行摘要写入 `output/pipeline_result.json`。

### 方式 B：单原子独立调用

每个原子均可独立执行、检查中间 JSON/WAV 产物，便于人工校对翻译或替换某一步引擎后断点续跑：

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

### 嗅探与下载远程视频（`ovd fetch`）

`ovd fetch` 是平台无关的远程视频嗅探与下载原子能力，底层通过 `FETCHER_REGISTRY` 路由（目前实现 `bilibili`；后续接入新站点只需注册新的 `BaseVideoFetcher`）。向 `ovd ingest` 或 `ovd run` 传入已支持站点的链接或 ID 时，也会自动走该能力。

```bash
# 1. 仅嗅探元信息、登录态、分P与已解锁清晰度（不下载媒体文件）
uv run ovd fetch "https://www.bilibili.com/video/BV1GJ411x7h7" --sniff-only

# 2. 下载视频 + 封面 + 平台字幕（默认尝试读取本机 Chrome 登录态）
uv run ovd fetch "BV1GJ411x7h7" -o work/fetch -q 1080p --codec avc --cover --subs

# 3. 仅下载音频轨（.m4a）
uv run ovd fetch "https://b23.tv/xxxxxx" -o work/fetch --audio-only

# 4. 显式传入 Cookie（适合权限受限终端或服务器；切勿将 Cookie 提交到仓库）
uv run ovd fetch "BV1GJ411x7h7" --cookies ~/.config/ovd/cookies.txt
uv run ovd fetch "BV1GJ411x7h7" --cookie "SESSDATA=...; buvid3=..."
uv run ovd fetch "BV1GJ411x7h7" --cookies-from-browser none   # 强制游客模式（最高 480P）
```

> B 站游客模式最高仅开放 `480P`（`852×480`）；普通登录态可解锁 `720P`/`1080P`，大会员可解锁 `1080P+`/`4K`/`HDR`/`杜比`。若当前终端无权读取 Chrome Cookie，默认会安全回退到游客模式并提示原因（传 `--strict-auth` 可直接报错阻断）。输出目录包含 `.mp4`/`.m4a`、`sniff_result.json` 与 `fetch_result.json`。

### 生成平台发布包

成片渲染后，用 `ovd prepare-publish` 做离线预检，并把发布物料集中到一个目录。命令和清单按多平台设计，目前只实现 `youtube` 的常规视频规则，不含 Shorts 专项检查。无需登录，也不会上传。

先保存 `publish.json`，填写标题、可选简介和成片的实际音轨语言：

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

如果已经有成片，且暂不需要字幕或封面，也可以直接打包：

```bash
uv run ovd prepare-publish --platform youtube --video final.mp4 \
  --metadata publish.json --output work/publish/youtube-en
```

- `--video` 和 `--pipeline-result` 二选一。后者会自动带上流水线清单里的 SRT；可以用 `--subtitle captions.srt` 补充或覆盖。包含 SRT 时必须填写 `--subtitle-language`，它可以和成片音轨的 `video_language` 不同。
- `--thumbnail` 可省略。YouTube 常规长视频建议使用 16:9 的 JPEG 或 PNG 封面，宽度至少 640 像素。
- 输出目录必须尚不存在。目录内有原样复制的成片、所提供的 SRT 和封面、`title.txt`、`description.txt` 及 `publish_manifest.json`。清单路径是相对路径，整个目录可以移动或交接。

预检结果分三级：`ERROR` 阻止打包（如字幕时间越界），`WARNING` 提示优化建议（如视频非 H.264），`REVIEW` 提醒哪些事项仍需人工决定。示例 `publish.json` 中的确认项可保留 `null`（未确认），或在检查后填写 `true` / `false`；明确填写 `rights_confirmed: false` 会阻止打包。

到 YouTube Studio 手动上传包里的成片，复制标题和简介，再按需添加字幕与封面。建议先设为**私密**，预览成片并查看平台版权检查结果，确认儿童受众和 AI 披露设置后再公开。

### 方式 C：Python SDK 调用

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

## 基准测试集体系（Benchmark Suite）

为保证仓库轻量且遵守开源素材协议，**Git 仅跟踪每个用例的声明与阈值配置（`benchmarks/cases/*/case.yaml`），不提交大型音视频二进制文件**。所有基准音视频与真值（`vocals.wav`、`bgm.wav`、`transcript.json`、`translation.json`、`diarization.rttm`、`subtitle_masks.json`、`clean_video.mp4`）均可通过内置 CLI 从公开开源数据集**确定性拉取与合成**。

### 分层设计（L0 / L1 / L2）

| 层级 | 构建命令 | 规模与体积 | 覆盖范围与用途 |
| :--- | :--- | :--- | :--- |
| **L0 离线冒烟** | `ovd bench init-smoke` | 1 用例（`tc00_smoke`，3s，~200 KB） | 零网络、零外部下载，用于 CI 与快速功能自检 |
| **L0 核心真值集** | `ovd bench fetch --tier L0` | 4 套端到端用例（~35–50 MB） | 从 Google FLEURS + Seed-TTS-Eval + Blender *Tears of Steel* (CC-BY 3.0) 构建 `tc01`、`tc02`、`tc03`、`tc05` |
| **L1 多场景开发集** | `ovd bench fetch --tier L1` | 12 套端到端用例 + 2 数据池（~1.5 GB） | 在 L0 基础上新增 8 套压力测试（快语速 1.22x、4 人叠声、`-6 dB` 强电音 BGM、`+8 dB` 混响粉噪、人脸+角标保护、短剧顶部标题+底部黄字区分、5 分钟长视频稳定性） |
| **L2 权威中文全量池** | `ovd bench fetch-l2` | 6 大开源数据源，**27,881 条 / 35.17 小时**（~6.6 GB） | 拉取 `CH-SIMS`（构建 `tc04` 高情绪电影对白）、`AliMeeting Eval_Ali`（构建 `l2_s04` 真实远场多人会议）、`M3ED`（7 情绪电视剧对白）、完整 `FLEURS`、完整 `Seed-TTS-Eval` 及 `TencentARC/VTLayout` |

### 内置端到端视频用例一览（14 套就绪 + 2 扩展槽位）

| Case ID | 类别 / 画幅 | 时长 / 句数 / 人数 | 重点考察维度 |
| :--- | :---: | :---: | :--- |
| `tc01_knowledge_clean` | knowledge / `16:9` | 39.2s / 4 句 / 1 人 | 纯净标准普通话转写、翻译、跨语种音色克隆基准 |
| `tc02_knowledge_bgm_codeswitch` | knowledge / `16:9` | 53.7s / 4 句 / 1 人 | **全 8 原子真值闭环**：真实 BGM + 硬字幕 + 右上角标保护 + 全套 GT |
| `tc03_drama_dialogue_overlap` | drama / `9:16` | 51.7s / 9 句 / 3 人 | 3 人短剧对话、叠声抢话、BGM 分离与多说话人 RTTM |
| `tc04_drama_high_emotion` | drama / `9:16` | 25.3s / 8 句 / 2 人 | CH-SIMS 真实国产影视高情绪急促台词（由 `fetch-l2 -s ch_sims` 构建） |
| `tc05_drama_dynamic_hardsub` | drama / `9:16` | 43.8s / 3 句 / 1 人 | 竖屏高动态电影画面 + 粗体黄字短剧硬字幕擦除与压制 |
| `l1_s01_knowledge_25seg` | knowledge / `16:9` | 310.4s / 25 句 / 1 人 | 中长篇知识视频 25 句稳定转写与翻译一致性 |
| `l1_s03_fast_paced_explainer` | knowledge / `16:9` | 127.2s / 15 句 / 1 人 | `1.22x` 快语速口播，重点压测翻译时长压缩与混音变速 |
| `l1_s04_drama_4spk_overlap` | drama / `9:16` | 41.3s / 8 句 / 4 人 | 4 角色短剧高频 `-0.45s` 重叠抢话与精准 4 人声纹聚类 |
| `l1_s06_heavy_electronic_bgm` | drama / `9:16` | 129.1s / 12 句 / 1 人 | `-6 dB` 强节奏电子配乐，压测人声/BGM 分离极限 |
| `l1_s07_noisy_reverb_speech` | mixed / `9:16` | 174.9s / 15 句 / 1 人 | 室内三抽头混响 + `+8 dB` 户外粉噪，暴露无去混响物理边界 |
| `l1_s08_hardsub_face_logo` | knowledge / `16:9` | 106.7s / 10 句 / 1 人 | 人物近景硬字幕 + 固定频道角标（验证角标零误擦） |
| `l1_s09_drama_title_and_subs` | drama / `9:16` | 115.3s / 10 句 / 1 人 | 暗场景同时存在顶部剧集标题 + 角标 + 底部字幕（验证三类精准区分） |
| `l1_s10_longform_5min` | knowledge / `16:9` | 331.0s / 30 句 / 1 人 | 5.5 分钟连续长视频全链路内存与音画漂移压测 |
| `l2_s04_alimeeting_real` | drama / `audio` | 97.5s / 10 句 / 4 人 | AliMeeting 真实 8 米远场会议室 4 人对话（由 `fetch-l2 -s alimeeting_eval` 构建） |
| `tc06_real_short_bovtext` *(可选)* | mixed / `9:16` | 按需导入 | 通过 `ovd bench import bovtext <dir>` 导入 OpenDataLab BOVText |
| `tc07_real_production_gold` *(私有槽位)* | mixed / `9:16` | 用户自备 | 放入自有业务真实片源（已被 `.gitignore` 忽略），用于上线前最终验收 |

查看本地测试集就绪状态与时长统计：

```bash
uv run ovd bench list
uv run ovd bench stats
```

---

## 完整复现指南（Reproducing Benchmarks）

### 1. 代码规范检查与单元测试（零网络、约 3 秒）

```bash
uv run ruff check src tests
uv run pytest
# Expected: 48 passed
```

### 2. 离线冒烟验证（无需下载数据集、无需 API Key）

```bash
uv run ovd bench init-smoke
uv run ovd bench run -c tc00_smoke -a ingest
```

### 3. 下载基准测试集

```bash
# 快速体验：拉取 L0 核心 4 用例（~40 MB，含全 8 步真值 tc02）
uv run ovd bench fetch --tier L0

# 完整开发回归：拉取 L1（12 用例，~1.5 GB）
uv run ovd bench fetch --tier L1

# 可选：拉取 L2 权威中文全量池（按需指定数据源，或省略 -s 拉取全部 6 项）
uv run ovd bench fetch-l2 -s ch_sims -s alimeeting_eval
```

### 4. 分原子基准复现与模型 A/B 对比

每次 `ovd bench run` 都会在 `benchmarks/reports/<timestamp>_<git_sha>/` 下自动输出 `report.md` 与 `summary.json`；传入 `--baseline <旧 summary.json>` 即可生成逐指标回归 Diff 表：

```bash
# Atom 02 人声/BGM 分离（可切换 --separator-provider bs_roformer | mel_band_roformer | htdemucs）
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -c tc03_drama_dialogue_overlap -c l1_s06_heavy_electronic_bgm -a separate

# Atom 03 转写 + 多说话人聚类（可切换 --asr-provider qwen3_asr | mlx_whisper）
uv run ovd bench run -c tc01_knowledge_clean -c tc03_drama_dialogue_overlap -c l1_s04_drama_4spk_overlap -a transcribe

# Atom 04 翻译 + 跨家族 GEMBA-MQM 自动裁判（需配置 OVD_LLM_API_KEY 与 OVD_JUDGE_LLM_MODEL）
uv run ovd bench run -c tc01_knowledge_clean -c tc02_knowledge_bgm_codeswitch -c tc03_drama_dialogue_overlap -c tc04_drama_high_emotion -a translate --llm-judge

# Atom 05 零样本克隆配音 + 本地回环 WER / WeSpeaker 跨语种 SIM 评测
uv run ovd bench run -c tc01_knowledge_clean -c tc02_knowledge_bgm_codeswitch -c tc03_drama_dialogue_overlap -a dub

# Atom 06 对齐变速 + 压低混音 + EBU R128 母带
uv run ovd bench run -c tc01_knowledge_clean -c tc02_knowledge_bgm_codeswitch -a mix

# Atom 07A/B 硬字幕检测与无痕擦除（覆盖知识角标、短剧顶部标题、9:16 动景）
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -c tc05_drama_dynamic_hardsub -c l1_s08_hardsub_face_logo -c l1_s09_drama_title_and_subs -a detect_subs -a erase
# 可选 Apple Silicon GPU 影视级 ProPainter 精修档：
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -c tc05_drama_dynamic_hardsub -a detect_subs -a erase --erase-provider propainter_mps
```

### 5. 复现完整 8 原子端到端成片（`01 → 08`）

```bash
# 复现 16:9 知识科普全 8 步端到端基准（自动串联 01..08 并逐项打分）
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch \
  -a ingest -a separate -a transcribe -a translate -a dub -a mix -a detect_subs -a erase -a render

# 复现 9:16 竖屏短剧字幕本地化链路（翻译 + 检测 + 擦除 + 压制）
uv run ovd bench run -c tc05_drama_dynamic_hardsub \
  -a ingest -a translate -a detect_subs -a erase -a render

# 带回归 Diff 对比（对比任意两次实验）
uv run ovd bench run -c tc02_knowledge_bgm_codeswitch -a separate \
  --baseline benchmarks/reports/<prev_run>/summary.json
```

---

## 实测基准结果（Apple M2 16GB）

以下全部为 OpenVividDub 在 **Apple M2（16 GB 统一内存）+ macOS + 默认配置** 下的真实基准运行结果（非估算值）：

| 原子 / 阶段 | 测试用例 | 关键实测指标 | 结论 |
| :--- | :--- | :--- | :---: |
| **01 Ingest** | 全量 15 用例 | 15/15 音画时长漂移 `<= 33 ms`，48k/16k 抽轨全部精确对齐 | `PASS` |
| **02 Separate** (`BS-RoFormer` MLX) | `tc02` / `tc03` / `l1_s06`（`-6 dB` 强电音） | 人声 `SI-SDR 23.18–25.83 dB`，BGM 人声残余清除率 `> 99.998%`，推理速度约 `1.5x RT` | `PASS` |
| **03 Transcribe** (`Qwen3-ASR-1.7B` + Pyannote/WeSpeaker) | `tc03`（3 人）/ `l1_s04`（4 人叠声） | 中文 `CER 1.55%–1.92%`，`DER 4.87%–5.17%`，说话人混淆 `0.00%–0.07%`，说话人数 `100%` 精确 | `PASS` |
| **04 Translate** (`DeepSeek` + 跨家族 `Kimi-K3` 裁判) | 6 套知识 + 短剧用例 | 6/6 跨家族 `GEMBA-MQM 84.0–94.0`，`0%` 超速句（`<= 1.233x`），术语命中 `100%`，`chrF 56.9–65.3`，6 用例总费 `¥0.0227` | `PASS` |
| **05 Dub** (`Qwen3-TTS-1.7B-8bit` x-vector) | `tc01` / `tc02` / `tc03`（3 人）/ `tc04` | 英文回环 `WER 0.0%–2.5%`，跨语种声纹 `SIM 0.671–0.728`，零底噪串扰 | `PASS` |
| **06 Mix** (`librubberband` + EBU R128) | `tc01` / `tc02` 6 原子串联 | 响度 `-14.00 ~ -14.05 LUFS`，真峰值 `<= -1.15 dBFS`，`0` 重叠，借位压缩后仅 `1.00–1.10x` 变速 | `PASS` |
| **07A Detect Subs** (`RapidOCR` + 分类过滤) | `tc02` / `tc05` / `l1_s08` / `l1_s09` | 4/4 `F1 = 1.000`，`IoU 0.716–0.722`，角标与顶部标题误报 `FP = 0.0%`，`OCR CER 0.0%–4.21%` | `PASS` |
| **07B Erase** (`OpenCVFastSubEraser`) | `tc02` / `tc05` / `l1_s08` / `l1_s09` | 4/4 非字幕区 `PSNR 42.73–45.63 dB`（角标/标题零损），时域闪烁 `0.882–0.995`；动态背景掩码内部 Telea `PSNR 18.8–19.7 dB`（`WARN`，覆盖新字幕时可用） | `PASS / WARN` |
| **08 Render + 全 8 步 E2E** | `tc02`（`16:9` 53.7s 全链路） | 全 8 步总耗时 **`198.7 s`**，总 API 费用 **`¥0.0030`**，`1280×720` 输出，音画漂移 **`0.0 ms`**，`0` 字幕重叠，`0` 超行 | `PASS` |
| **9:16 竖屏短剧字幕本地化** | `tc05`（`9:16` 43.8s `04→07→08`） | 总耗时 **`40.3 s`**，总 API 费用 **`¥0.0018`**，`720×1280` 输出，音画漂移 **`11.7 ms`**，`0` 重叠，`0` 超行 | `PASS` |

### L0 全 8 原子端到端复现实测与图表分析（Apple M4 16GB）

以下为在 **Apple M4（16 GB 统一内存）+ macOS + 全外置磁盘目录隔离** 环境下，对 L0 全部 4 套端到端视频用例连续执行完整 8 原子链路（`01_ingest → 02_separate → 03_transcribe(Pyannote 3.1) → 04_translate(DeepSeek-V4.1-Flash + GPT-6.2-Astra 跨家族裁判) → 05_dub(Qwen3-TTS + 回环 WER/WeSpeaker SIM) → 06_mix → 07A_detect_subs → 07B_erase → 08_render`，Run ID `20261201_135554_03f297f`）的热缓存实测结果：

![OpenVividDub Apple M4 16GB L0 全 8 原子实测基准看板](docs/assets/benchmark_m4_l0_dashboard.png)

#### 1. 4 套 L0 基准视频核心指标汇总

| 用例 ID（画幅 / 时长） | 02 人声 SI-SDR | 03 CER / DER | 04 跨家族 MQM | 05 回环 WER / SIM | 06 响度 / 变速 | 07 检测 F1 / 非字幕 PSNR / VMAF | 08 音画漂移 | 总耗时 (RTF) | API 费用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tc01_knowledge_clean`** (`16:9` · 39.2s · 1人) | `23.47 dB` (`PASS`) | `7.89%`* (`FAIL`) / — | **`88.0`** (`PASS`) | `1.56%` / `0.536` | `-14.08 LUFS` / `1.00x` | 无硬字幕 (`PASS`) | **`0.0 ms`** | `282.0 s` (`7.2×`) | `¥0.0037` |
| **`tc02_knowledge_bgm_codeswitch`** (`16:9` · 53.7s · 1人) | `23.32 dB` (`PASS`) | **`1.85%`** (`PASS`) / — | **`88.0`** (`PASS`) | `1.51%` / `0.618` | `-14.04 LUFS` / `1.14x` | `F1 1.00` (`FP 0%`) / `45.43 dB` / `84.05` | **`0.0 ms`** | `302.7 s` (`5.6×`) | `¥0.0028` |
| **`tc03_drama_dialogue_overlap`** (`9:16` · 51.7s · 3人) | **`25.10 dB`** (`PASS`) | **`1.92%`** / **`4.49%`** (`3/3`) | **`86.0`** (`PASS`) | `4.64%` / `0.650` | `-14.01 LUFS` / `1.49x` | 无硬字幕 (`PASS`) | **`0.0 ms`** | `223.4 s` (`4.3×`) | `¥0.0056` |
| **`tc05_drama_dynamic_hardsub`** (`9:16` · 43.8s · 1人) | `22.41 dB` (`PASS`) | **`0.00%`** (`PASS`) / — | `77.0`** (`WARN`) | `2.38%` / `0.590` | `-14.15 LUFS` / `1.36x` | `F1 1.00` (`FP 0%`) / `45.62 dB` / `87.33` | **`0.0 ms`** | `194.9 s` (`4.5×`) | `¥0.0033` |

> \* `tc01` 表观 `CER 7.89%` 为中文口语数字（`两千`/`第一千`）与真值阿拉伯数字（`2000`/`1000`）的 ITN 格式差异及生僻译名同音字所致（见 `ASR-01 / ASR-02`）；\*\* `tc05` 虽然中文转写达 `0.00%` 零错字，但 VAD 在句中停顿将“国外”切分至相邻两段边界，触发下游单段翻译歧义。

```mermaid
xychart-beta
    title "Apple M4 16GB 各阶段平均推理耗时分布（4 套 L0 视频均值，秒）"
    x-axis ["01 Ingest", "02 Separate", "03 Transcribe", "04 Translate", "05 Dub", "06 Mix", "07A Detect", "07B Erase", "08 Render"]
    y-axis "平均耗时 (秒)" 0 --> 70
    bar [0.37, 54.44, 64.12, 14.64, 56.78, 0.97, 41.00, 15.35, 3.09]
```

#### 2. 端到端实测核心结论

1. **全链路稳定成片与极致低成本**：4 套涵盖 `16:9` 知识科普与 `9:16` 多人/动景短剧的测试视频（总片长 `188.3 s`）在 Apple M4 16GB 上均 100% 顺利输出最终成片（`final_dubbed.mp4`）；**4/4 音画漂移严格为 `0.0 ms`**、**零字幕重叠**、**零超行**、**EBU R128 响度精准收敛在 `-14.01 ~ -14.15 LUFS`**；全部 4 套视频端到端云端 API 总费用仅 **`¥0.0154`**（均摊约 **`¥0.0039/条`**）。
2. **核心本地 MLX 引擎与字幕检测表现优异**：
   - **人声分离（BS-RoFormer MLX）**：4/4 用例人声 `SI-SDR` 稳定在 `22.41–25.10 dB`（远超 `12–13 dB` 阈值），3 人短剧 BGM 分离同步达到 `12.26 dB` (`PASS`)。
   - **多说话人聚类（Pyannote 3.1 MPS + WeSpeaker）**：在 3 人叠声短剧 `tc03` 上实测 `DER = 4.49%`、说话人混淆率仅 `0.55%`、说话人数 **`3/3` 100% 精准**；常规语音中文转写 `CER` 为 `0.00%–1.92%`。
   - **硬字幕检测与角标保护（RapidOCR）**：`tc02` 与 `tc05` 检出率均达 **`F1 = 1.000`**、`OCR CER = 0.0%`、右上角标误报 **`FP = 0.0%`**，非字幕区 `PSNR 45.43–45.62 dB`（角标与背景几乎无损）。
   - **配音可懂度（Qwen3-TTS MLX）**：4/4 用例英文回环 `ASR WER = 1.51%–4.64%` 全部 `PASS`，零死音、零削波。
3. **耗时瓶颈定位（优化方向）**：在 Apple M4 16GB 上热缓存全 8 步端到端耗时为 `4.3×–7.2×` 实时（主要集中在 `03 Transcribe` 平均 `64.1 s`、`05 Dub` 平均 `56.8 s`、`02 Separate` 平均 `54.4 s` 及 `16:9` 场景下的 `07A Detect` `67–73 s`）；而 FFmpeg 抽轨、混音与 VideoToolbox 渲染三步合计仅约 `4.4 s/视频`。对纯口播干声跳过分离、对非硬字幕视频使用 `--solution dub` 可显著提速。
4. **端到端串联暴露的 3 类真实工程边界**：
   - **上游切分边界耦合（新发现）**：`tc05` 在 `03_transcribe` 中虽实现 `0.00%` 零错字，但停顿切分将双字词“国外”拆到相邻两段（`...在国` / `外参加...`），导致下游 `04_translate` 误译并拉低 `GEMBA-MQM` 至 `77.0`；建议在 Atom `03 → 04` 交界处增加基于标点/词边界的短碎片合并策略。
   - **端到端参考音克隆与时长波动**：使用实时分离+切分参考音（而非真值参考音）时，本地 `Qwen3-TTS` 跨语种 `SIM` 实测为 `0.536–0.650`，且短剧短句 P95 时长比达 `1.60–2.24x`（经 Atom `06_mix` 借位压缩后控制在 `1.00–1.49x` 且零重叠）；商业短剧建议接入支持 `emotion + speed` 的商业 TTS（见 `DUB-01 / DUB-02`）。
   - **代理网关 PII 脱敏与 ITN 格式**：`tc03` 经第三方中转网关翻译时出现 `1` 处中文人名残留（`乔宝云`，复现 `TRN-01`），生产环境建议直连官方 LLM API；`tc01` 的 `7.89%` 表观 CER 源于汉字数字与阿拉伯数字格式差异（复现 `ASR-01`）。

#### 3. 真实 5 分钟科普视频全链路双语实战验证（Apple M4 16GB）

使用真实 720p 中文科普视频（`1280×720` @ 30fps、`300.1 s`，含片头标题卡、科普 BGM 与底部中文硬字幕）执行一键双语全本地化（`ovd run input_5min.mp4 --solution full --category knowledge --bilingual`）：

- **总耗时与成本**：全 8 原子端到端总耗时 **`909.5 s`（`3.03× RT`）**，云端翻译总费用 **`¥0.0193`**（分阶段：`01 Ingest 0.6s`、`02 Separate 208.7s`、`03 Transcribe 78.8s`、`04 Translate 36.0s`、`05 Dub 166.4s`、`06 Mix 3.1s`、`07A Detect 309.9s`、`07B Erase 83.3s`、`08 Render 20.8s`）。
- **端到端质量验收**：精准识别单主讲人并完成 **43 句**口语翻译（`0` 空译/中文残留、术语 `100%`）与零样本音色克隆配音（`0` 死音、`0.0` 削波）；检出并擦除 **121 条**硬字幕且自动保护 **31 处**片头/场景文字；混音母带达到 **`-14.09 LUFS`**、峰值 **`-1.15 dBFS`**、`0` 重叠、借位压缩后最大变速仅 **`1.055x`**；最终中英双语成片音画漂移 **`0.0 ms`**、`0` 字幕重叠、`0` 超行。

---

## 已知边界与商业升级建议

我们坚持**透明披露本地开源引擎的物理与能力边界**（详见完整记录 [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)）：

1. **高情绪短剧配音（`DUB-01 / DUB-02`）**：默认本地 `Qwen3-TTS-1.7B`（x-vector）在知识科普与常规对话中表现出色且免费，但暂不支持逐句情绪指令与精确 `speed` 控速。商业短剧出海（怒斥、哭腔、急促连台词）建议通过 `DUBBER_REGISTRY` 接入 **MiniMax Speech-2.6-HD** 或 **Fish Audio S1**。
2. **硬字幕擦除画质与速度分级（`ERS-01`）**：Atom 07 现内置三档本地引擎 —— `fast_opencv`（极速 CPU Telea）、`lama_mps`（默认均衡 Metal GPU 裁剪版 Big-LaMa，Apache-2.0，彻底消除 Telea 蝴蝶结涂抹块）与 `propainter_mps`（`--mode clean` / `--erase-mode clean`，纯 MPS 适配版 ROI-ProPainter，将 `tc02`/`tc05` `VMAF` 推升至 **`89.97` / `92.38` (`PASS`)**、`Mask PSNR` 提升 **`+4.86 ~ +6.04 dB`**）。macOS 上 `apple_vision` ANE 检测较 CPU RapidOCR 提速 **3.3×–5.1×** 且消除 PPT/封面误擦。注：ProPainter 运行时缓存权重受 NTU S-Lab License 1.0（非商业用途）约束；商业高速批处理可在 `SUB_ERASER_REGISTRY` 接入 Modal / 阿里云 IMS。
3. **翻译网关选择（`TRN-01`）**：部分第三方中转代理会对中文人名做透明 PII 脱敏替换，导致英文译文残留汉字人名；生产短剧建议直连官方 DeepSeek / OpenAI / Moonshot API。
4. **强混响 / 户外强噪（`SEP-01`）**：纯音乐分离模型 `BS-RoFormer` 不包含去混响模块，恶劣远场录音（如 `l1_s07`、`l2_s04`）后续可通过二阶段去混响模型进一步提纯。

---

## 项目结构

```text
OpenVividDub/
├── src/open_vivid_dub/
│   ├── atoms/          # 独立原子能力（ingest, fetch, separate, transcribe, translate, dub, mix, erase, render, publish）
│   ├── providers/      # 可热插拔引擎注册表与实现（FETCHER_REGISTRY, BS-RoFormer, Qwen3-ASR/TTS, OpenAI-Compat, Apple Vision/RapidOCR, LaMa/ProPainter MPS）
│   ├── publishers/     # 平台发布预检规则（YouTube）
│   ├── server/         # 本地 Web Studio FastAPI 后端、HTTP Range 媒体流与隔离任务队列
│   ├── schemas/        # 强类型 Pydantic 阶段契约与评测报告 Schema
│   ├── evals/          # 8 维全自动评测模块（SI-SDR, CER/DER, chrF/MQM, WER/SIM, LUFS, PSNR/VMAF）
│   ├── bench/          # L0/L1/L2 数据集拉取合成、OpenDataLab 导入、基准运行器与 Markdown/Diff 报告器
│   ├── pipeline.py     # 三套端到端方案编排器（full / dub / sub），支持断点续跑与进度回调
│   ├── media_tools.py  # ffmpeg-full / ffprobe 能力探测与解析
│   └── cli.py          # `ovd` 命令行入口（含 `ovd ui`）
├── web/                # 本地 Web Studio 前端源码（React 19 + TypeScript + Vite + Tailwind CSS）
├── ovd-ui.sh           # Studio Web 服务启停管理脚本（start / stop / restart / status / logs）
├── benchmarks/cases/   # 17 套声明式用例配置与通过阈值（case.yaml，不含大文件）
├── tests/              # 离线单元测试（覆盖全部原子能力、远程嗅探下载、Web 后端 API 与评测器）
├── docs/
│   ├── KNOWN_ISSUES.md # 已知问题、实测数据与商业升级路线图
│   └── assets/         # 实测基准可视化看板图（中/英双版）与 Studio UI 界面截图
├── README.md           # 英文主文档（默认）
├── README_ZH.md        # 简体中文文档
├── .env.example        # 环境变量配置模板
├── pyproject.toml      # 项目元数据、依赖与可选 extras 定义
└── LICENSE             # Apache License 2.0
```

---

## 开源协议与致谢

本项目基于 [Apache License 2.0](LICENSE) 开源。

感谢以下优秀开源项目与公开数据集对 OpenVividDub 的支撑：

- **音频与语音**：[BS-RoFormer](https://github.com/ZFTurbo/Music-Source-Separation-Training) / `mlx-audio-separator`、[Qwen3-ASR & Qwen3-TTS](https://github.com/QwenLM) / `mlx-audio`、[pyannote-audio](https://github.com/pyannote/pyannote-audio)、[WeSpeaker](https://github.com/wenet-e2e/wespeaker)、[FFmpeg & Rubber Band](https://ffmpeg.org/)
- **视觉、OCR 与视频修复**：[Apple Vision](https://developer.apple.com/documentation/vision)、[RapidOCR](https://github.com/RapidAI/RapidOCR)、[OpenCV](https://opencv.org/)、[LaMa](https://github.com/advimman/lama)（Apache-2.0）、[ProPainter](https://github.com/sczhou/ProPainter)（可选运行时缓存权重，受 S-Lab License 1.0 非商业协议约束）
- **公开基准数据集**：Google FLEURS、ByteDance Seed-TTS-Eval、AliMeeting、CH-SIMS、M3ED、TencentARC/VTLayout、Blender Foundation *Tears of Steel* (CC-BY 3.0)
