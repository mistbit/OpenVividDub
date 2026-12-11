"""Unified `ovd` CLI for running atomic capabilities, diagnostics, and benchmarks."""

from __future__ import annotations

import importlib.util
import platform
import subprocess
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from open_vivid_dub import __version__
from open_vivid_dub.atoms.dub import dub as run_dub
from open_vivid_dub.atoms.dub import load_speaker_refs, verify_dub
from open_vivid_dub.atoms.erase import detect_subs as run_detect_subs
from open_vivid_dub.atoms.erase import erase as run_erase
from open_vivid_dub.atoms.erase import verify_detect_subs, verify_erase
from open_vivid_dub.atoms.fetch import download_video as run_download_video
from open_vivid_dub.atoms.fetch import sniff_video as run_sniff_video
from open_vivid_dub.atoms.fetch import verify_fetch
from open_vivid_dub.atoms.ingest import ingest as run_ingest
from open_vivid_dub.atoms.ingest import verify_ingest
from open_vivid_dub.atoms.mix import mix as run_mix
from open_vivid_dub.atoms.mix import verify_mix
from open_vivid_dub.atoms.publish import (
    MANIFEST_FILENAME,
    PUBLISH_PLATFORMS,
    PublishPreflightError,
    prepare_publish_package,
)
from open_vivid_dub.atoms.render import render as run_render
from open_vivid_dub.atoms.render import verify_render
from open_vivid_dub.atoms.separate import separate as run_separate
from open_vivid_dub.atoms.separate import verify_separate
from open_vivid_dub.atoms.transcribe import transcribe as run_transcribe
from open_vivid_dub.atoms.transcribe import verify_transcribe
from open_vivid_dub.atoms.translate import translate as run_translate
from open_vivid_dub.atoms.translate import verify_translate
from open_vivid_dub.bench.importers import import_bovtext, import_bstc, import_ch_sims
from open_vivid_dub.bench.l2_fetcher import L2_SOURCES, fetch_l2_sources
from open_vivid_dub.bench.loader import discover_cases
from open_vivid_dub.bench.runner import IMPLEMENTED_ATOMS, run_benchmark
from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.bench.tiers import TierName, fetch_tier
from open_vivid_dub.config import get_settings
from open_vivid_dub.lang import validate_supported_lang
from open_vivid_dub.media_tools import resolve_ffmpeg, resolve_ffprobe
from open_vivid_dub.pipeline import PipelineResult, SolutionMode, run_pipeline
from open_vivid_dub.providers.dubbers import DUBBER_REGISTRY
from open_vivid_dub.providers.erasers import SUB_DETECTOR_REGISTRY, SUB_ERASER_REGISTRY
from open_vivid_dub.providers.fetchers import FETCHER_REGISTRY
from open_vivid_dub.providers.separators import SEPARATOR_REGISTRY
from open_vivid_dub.providers.transcribers import TRANSCRIBER_REGISTRY
from open_vivid_dub.providers.translators import TRANSLATOR_REGISTRY
from open_vivid_dub.schemas import CheckStatus, PublishMetadata, SubtitleMaskDoc

app = typer.Typer(
    name="ovd",
    help="OpenVividDub — modular, benchmark-driven AI video localization CLI.",
    no_args_is_help=True,
)
bench_app = typer.Typer(help="Benchmark cases and automated regression reports.")
app.add_typer(bench_app, name="bench")

console = Console()


def _status_style(status: CheckStatus) -> str:
    return {
        CheckStatus.PASS: "[bold green]PASS[/bold green]",
        CheckStatus.WARN: "[bold yellow]WARN[/bold yellow]",
        CheckStatus.FAIL: "[bold red]FAIL[/bold red]",
        CheckStatus.SKIP: "[dim]SKIP[/dim]",
    }[status]


def _check_ffmpeg_filters(ffmpeg_bin: str | None) -> tuple[bool, bool]:
    if not ffmpeg_bin:
        return False, False
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    has_ass = " subtitles " in out or " ass " in out
    has_drawtext = " drawtext " in out
    return has_ass, has_drawtext


@app.command("version")
def version_cmd() -> None:
    """Print OpenVividDub version."""
    console.print(f"open-vivid-dub {__version__}")


@app.command("doctor")
def doctor_cmd() -> None:
    """Inspect local runtime, FFmpeg capabilities, optional packages, and API keys."""
    settings = get_settings()
    table = Table(title="OpenVividDub Environment Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Detail")

    py_ver = platform.python_version()
    py_ok = py_ver.startswith(("3.11.", "3.12."))
    table.add_row(
        "Python Runtime",
        _status_style(CheckStatus.PASS if py_ok else CheckStatus.WARN),
        f"{py_ver} ({platform.machine()}) — recommended: 3.11 or 3.12",
    )

    try:
        ffmpeg_bin: str | None = resolve_ffmpeg()
        ffprobe_bin: str | None = resolve_ffprobe()
    except FileNotFoundError:
        ffmpeg_bin, ffprobe_bin = None, None
    table.add_row(
        "FFmpeg / ffprobe",
        _status_style(CheckStatus.PASS if (ffmpeg_bin and ffprobe_bin) else CheckStatus.FAIL),
        ffmpeg_bin or "Missing! Install via `brew install ffmpeg-full`",
    )

    has_ass, has_drawtext = _check_ffmpeg_filters(ffmpeg_bin)
    table.add_row(
        "FFmpeg Subtitle Filters (ass/drawtext)",
        _status_style(CheckStatus.PASS if (has_ass and has_drawtext) else CheckStatus.WARN),
        (
            "libass + drawtext available"
            if (has_ass and has_drawtext)
            else "Missing libass/drawtext — install `brew install ffmpeg-full` for Atom 08 render"
        ),
    )

    optional_pkgs = [
        ("httpx", "Remote video fetchers / cloud HTTP"),
        ("yt_dlp", "Atom 01 & fetcher fallback URL download"),
        ("mlx_audio_separator", "Atom 02 Mel-Band RoFormer (MLX)"),
        ("mlx_whisper", "Atom 03 Whisper Turbo (MLX)"),
        ("pyannote.audio", "Atom 03 Speaker Diarization"),
        ("openai", "Atom 04 Cloud LLM Translation"),
        ("mlx_audio", "Atom 05 Local Qwen3-TTS (MLX)"),
        ("rapidocr_onnxruntime", "Atom 07 Local Hard-Sub OCR"),
        ("cv2", "Atom 07 Local Fast Erase"),
    ]
    for mod, purpose in optional_pkgs:
        try:
            installed = importlib.util.find_spec(mod) is not None
        except (ModuleNotFoundError, ValueError):
            installed = False
        table.add_row(
            f"Pkg: {mod}",
            _status_style(CheckStatus.PASS if installed else CheckStatus.SKIP),
            f"{'Installed' if installed else 'Not installed yet'} ({purpose})",
        )

    key_checks = [
        ("HF_TOKEN", settings.hf_token, "Free token for local pyannote diarization"),
        ("OVD_LLM_API_KEY", settings.llm_api_key, f"Translation LLM ({settings.llm_model})"),
        (
            "OVD_FETCH_COOKIES_FILE",
            str(settings.fetch_cookies_file) if settings.fetch_cookies_file else None,
            "Optional Netscape cookies.txt for authenticated video fetch",
        ),
        (
            "OVD_FETCH_COOKIE",
            settings.fetch_cookie,
            "Optional raw Cookie header for authenticated video fetch",
        ),
        (
            "OVD_FETCH_COOKIES_FROM_BROWSER",
            settings.fetch_cookies_from_browser,
            "Browser cookie source for remote video fetch (default: chrome)",
        ),
    ]
    for env_name, val, desc in key_checks:
        configured = bool(val)
        table.add_row(
            f"Env: {env_name}",
            _status_style(CheckStatus.PASS if configured else CheckStatus.SKIP),
            f"{'Configured' if configured else 'Not set'} — {desc}",
        )

    console.print(table)


@app.command("ingest")
def ingest_cmd(
    source: Annotated[str, typer.Argument(help="Local video file path or remote URL (yt-dlp).")],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for WAVs and media_info.json.",
        ),
    ] = Path("work/01_ingest"),
    copy_video: Annotated[
        bool,
        typer.Option("--copy-video", help="Copy local source video into output directory."),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run deterministic Atom 01 checks."),
    ] = True,
) -> None:
    """Atom 01: Acquire local video or URL, inspect streams, and extract 48k + 16k WAVs."""
    result = run_ingest(source, output_dir, copy_video=copy_video)
    console.print(
        f"[green]Ingested[/green] {result.video_path} -> {output_dir} ({result.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_ingest(result)
        table = Table(title=f"Atom 01 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("fetch")
def fetch_cmd(
    source: Annotated[
        str,
        typer.Argument(help="Remote video URL, shortlink, or platform video ID."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for downloaded media & JSON."),
    ] = Path("work/fetch"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=(
                "Fetcher platform provider (auto or registered: "
                f"{', '.join(FETCHER_REGISTRY.list_names())})."
            ),
        ),
    ] = None,
    sniff_only: Annotated[
        bool,
        typer.Option(
            "--sniff-only",
            "--probe",
            "-n",
            help="Sniff video metadata & unlocked qualities without downloading.",
        ),
    ] = False,
    quality: Annotated[
        str,
        typer.Option(
            "--quality",
            "-q",
            help="Quality preference: best, 4k, 1080p60, 1080p+, 1080p, 720p, 480p, 360p, or qn.",
        ),
    ] = "best",
    codec: Annotated[
        Literal["auto", "avc", "hevc", "av1"],
        typer.Option("--codec", help="Preferred video codec: auto | avc | hevc | av1."),
    ] = "auto",
    part: Annotated[
        int | None,
        typer.Option("--part", min=1, help="Part/episode index for multi-part videos."),
    ] = None,
    audio_only: Annotated[
        bool,
        typer.Option("--audio-only", help="Download audio stream only (.m4a)."),
    ] = False,
    cover: Annotated[
        bool,
        typer.Option("--cover", help="Also download cover image."),
    ] = False,
    subtitles: Annotated[
        bool,
        typer.Option(
            "--subtitles",
            "--subs",
            help="Also download available platform subtitles (.srt).",
        ),
    ] = False,
    cookies_file: Annotated[
        Path | None,
        typer.Option("--cookies", help="Path to Netscape cookies.txt file."),
    ] = None,
    cookie_string: Annotated[
        str | None,
        typer.Option(
            "--cookie",
            help="Raw Cookie header string (e.g. 'SESSDATA=...; buvid3=...').",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str,
        typer.Option(
            "--cookies-from-browser",
            help="Browser for cookie extraction (default: chrome; pass 'none' for guest).",
        ),
    ] = "auto",
    strict_auth: Annotated[
        bool,
        typer.Option(
            "--strict-auth",
            help="Fail instead of falling back to guest mode if browser cookie read fails.",
        ),
    ] = False,
    backend: Annotated[
        Literal["auto", "native", "yt_dlp"],
        typer.Option("--backend", help="Fetch backend: auto | native | yt_dlp."),
    ] = "auto",
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="HTTP/SOCKS5 proxy URL, or 'direct' to bypass env proxy."),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run deterministic FFprobe verification checks."),
    ] = True,
) -> None:
    """Sniff and download remote videos (bilibili, yt_dlp / YouTube & generic URLs)."""
    if sniff_only:
        sniff_res = run_sniff_video(
            source,
            provider=provider,
            part=part,
            cookies_file=cookies_file,
            cookie_string=cookie_string,
            cookies_from_browser=cookies_from_browser,
            strict_auth=strict_auth,
            proxy=proxy,
            output_dir=output_dir,
        )
        if sniff_res.auth_warning:
            console.print(f"[yellow]Auth notice:[/yellow] {sniff_res.auth_warning}")
        part_total = max(1, len(sniff_res.parts))
        console.print(
            f"[bold cyan]{sniff_res.title}[/bold cyan] "
            f"({sniff_res.platform} | {sniff_res.video_id or 'fallback'} | "
            f"P{sniff_res.part_number}/{part_total} | {sniff_res.duration_sec:.1f}s | "
            f"auth={sniff_res.auth_state} via {sniff_res.auth_source})"
        )
        if sniff_res.accept_descriptions:
            console.print(f"  Declared qualities: {', '.join(sniff_res.accept_descriptions)}")
        stream_table = Table(
            title=f"Unlocked Video Streams ({sniff_res.platform}, {sniff_res.elapsed_sec}s)"
        )
        stream_table.add_column("QN", justify="right")
        stream_table.add_column("Label")
        stream_table.add_column("Resolution")
        stream_table.add_column("FPS", justify="right")
        stream_table.add_column("Codec")
        stream_table.add_column("Bitrate (kbps)", justify="right")
        for vs in sniff_res.video_streams:
            stream_table.add_row(
                str(vs.quality_id),
                vs.quality_label,
                f"{vs.width}x{vs.height}",
                f"{vs.fps:.1f}",
                vs.codecs_raw,
                str(round(vs.bandwidth_bps / 1000)),
            )
        console.print(stream_table)
        if sniff_res.audio_streams:
            audio_desc = ", ".join(
                f"{a.quality_label} ({a.codecs_raw})" for a in sniff_res.audio_streams[:5]
            )
            console.print(f"  Audio streams: {audio_desc}")
        return

    res = run_download_video(
        source,
        output_dir,
        provider=provider,
        quality=quality,
        codec=codec,
        part=part,
        audio_only=audio_only,
        download_cover=cover,
        download_subtitles=subtitles,
        cookies_file=cookies_file,
        cookie_string=cookie_string,
        cookies_from_browser=cookies_from_browser,
        strict_auth=strict_auth,
        backend=backend,
        proxy=proxy,
    )
    if res.auth_warning:
        console.print(f"[yellow]Auth notice:[/yellow] {res.auth_warning}")
    if res.quality_degraded and res.degrade_reason:
        console.print(f"[yellow]Quality degraded:[/yellow] {res.degrade_reason}")
    console.print(
        f"[green]Downloaded[/green] ({res.platform}) {res.output_path} "
        f"({res.selected_quality_label or res.requested_quality}, "
        f"{res.file_size_bytes / 1_000_000:.2f} MB, {res.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_fetch(res)
        table = Table(title=f"Fetch Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("separate")
def separate_cmd(
    input_audio: Annotated[
        Path,
        typer.Argument(help="Input audio WAV/media file (e.g. source_audio_48k.wav)."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for vocals.wav & bgm.wav."),
    ] = Path("work/02_separate"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=f"Separator provider ({', '.join(SEPARATOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    model_filename: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Optional explicit checkpoint filename override."),
    ] = None,
    gt_vocals: Annotated[
        Path | None,
        typer.Option("--gt-vocals", help="Optional ground-truth vocals WAV for SI-SDR eval."),
    ] = None,
    gt_bgm: Annotated[
        Path | None,
        typer.Option("--gt-bgm", help="Optional ground-truth BGM WAV for SI-SDR eval."),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run SI-SDR or vocal-leak verification."),
    ] = True,
) -> None:
    """Atom 02: Separate speech vocals from BGM/SFX using MLX RoFormer or Demucs."""
    result = run_separate(
        input_audio,
        output_dir,
        provider=provider,
        model_filename=model_filename,
    )
    console.print(
        f"[green]Separated[/green] {result.input_audio_path} -> {output_dir} "
        f"({result.provider}, {result.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_separate(result, gt_vocals_path=gt_vocals, gt_bgm_path=gt_bgm)
        table = Table(title=f"Atom 02 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("transcribe")
def transcribe_cmd(
    vocals_audio: Annotated[
        Path,
        typer.Argument(help="Clean vocals WAV (from Atom 02) or speech audio/video file."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for transcript.json, diarization.rttm, and speaker_refs/.",
        ),
    ] = Path("work/03_transcribe"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=f"ASR provider ({', '.join(TRANSCRIBER_REGISTRY.list_names())}).",
        ),
    ] = None,
    model_repo: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Optional MLX Whisper HuggingFace repo override."),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option(
            "--language",
            "-l",
            help="Source language code: zh | en (or auto for Whisper; default: zh).",
        ),
    ] = "zh",
    diarize: Annotated[
        bool,
        typer.Option("--diarize/--no-diarize", help="Run local Pyannote 3.1 speaker diarization."),
    ] = True,
    gt_transcript: Annotated[
        Path | None,
        typer.Option("--gt-transcript", help="Optional ground-truth transcript.json for CER."),
    ] = None,
    gt_rttm: Annotated[
        Path | None,
        typer.Option("--gt-rttm", help="Optional ground-truth diarization.rttm for DER."),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run CER/DER & timing verification."),
    ] = True,
) -> None:
    """Atom 03: Transcribe speech, align word timestamps, diarize speakers & extract ref clips."""
    try:
        norm_lang = validate_supported_lang(language, default="zh", allow_auto=True)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--language") from exc
    doc = run_transcribe(
        vocals_audio,
        output_dir,
        provider=provider,
        model_repo=model_repo,
        language=norm_lang,
        diarize=diarize,
    )
    console.print(
        f"[green]Transcribed[/green] {doc.source_audio_path} -> {output_dir} "
        f"({len(doc.segments)} segs, {len(doc.speaker_refs)} speaker refs, {doc.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_transcribe(doc, gt_transcript_path=gt_transcript, gt_rttm_path=gt_rttm)
        table = Table(title=f"Atom 03 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("translate")
def translate_cmd(
    transcript_json: Annotated[
        Path,
        typer.Argument(help="Path to transcript.json emitted by Atom 03."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for translation_<lang>.json."),
    ] = Path("work/04_translate"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=f"Translator provider ({', '.join(TRANSLATOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Optional LLM model ID override."),
    ] = None,
    target_lang: Annotated[
        str,
        typer.Option("--target-lang", "-t", help="Target language code: zh | en (default: en)."),
    ] = "en",
    category: Annotated[
        str,
        typer.Option("--category", help="Genre style: knowledge | drama | mixed."),
    ] = "knowledge",
    glossary_file: Annotated[
        Path | None,
        typer.Option("--glossary", "-g", help="Optional JSON/YAML glossary mapping src->tgt."),
    ] = None,
    gt_translation: Annotated[
        Path | None,
        typer.Option("--gt-translation", help="Optional human translation_en.json for chrF."),
    ] = None,
    llm_judge: Annotated[
        bool,
        typer.Option("--llm-judge/--no-llm-judge", help="Run cross-family GEMBA-MQM LLM judge."),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run CPS, glossary, chrF, & MQM verification."),
    ] = True,
) -> None:
    """Atom 04: Context-, glossary-, and duration-aware spoken dubbing translation."""
    import yaml

    try:
        norm_tgt = validate_supported_lang(target_lang, default="en")
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--target-lang") from exc

    glossary: dict[str, str] | None = None
    if glossary_file is not None and glossary_file.exists():
        loaded = yaml.safe_load(glossary_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            glossary = {str(k): str(v) for k, v in loaded.items()}

    cat_norm = category if category in ("knowledge", "drama", "mixed") else "knowledge"
    doc = run_translate(
        transcript_json,
        output_dir,
        provider=provider,
        model=model,
        target_lang=norm_tgt,
        glossary=glossary,
        category=cat_norm,  # type: ignore[arg-type]
    )
    console.print(
        f"[green]Translated[/green] {len(doc.segments)} segs "
        f"({doc.source_lang}->{doc.target_lang}) -> {output_dir} "
        f"({doc.provider}:{doc.model}, {doc.elapsed_sec}s, est ¥{doc.estimated_cost_cny:.4f})"
    )

    if verify:
        eval_res = verify_translate(
            doc,
            category=cat_norm,
            glossary=glossary,
            gt_translation_path=gt_translation,
            enable_llm_judge=llm_judge,
        )
        table = Table(title=f"Atom 04 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("dub")
def dub_cmd(
    translated_json: Annotated[
        Path,
        typer.Argument(help="Path to translation_<lang>.json from Atom 04."),
    ],
    speaker_refs: Annotated[
        Path,
        typer.Option(
            "--speaker-refs",
            "-r",
            help="Path to transcript.json (with speaker_refs), speaker_refs/ dir, or a WAV file.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for segments/*.wav and dub_manifest.json.",
        ),
    ] = Path("work/05_dub"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=f"Dubber provider ({', '.join(DUBBER_REGISTRY.list_names())}).",
        ),
    ] = None,
    model_id: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Optional HuggingFace TTS model repo override."),
    ] = None,
    eval_wer_sim: Annotated[
        bool,
        typer.Option(
            "--eval-wer-sim/--no-eval-wer-sim",
            help="Compute local round-trip ASR WER and WeSpeaker cosine similarity.",
        ),
    ] = True,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run Atom 05 dub verification."),
    ] = True,
) -> None:
    """Atom 05: Synthesize voice-cloned speech per translated segment using MLX TTS."""
    refs = load_speaker_refs(speaker_refs)
    manifest = run_dub(
        translated_json,
        refs,
        output_dir,
        provider=provider,
        model_id=model_id,
    )
    console.print(
        f"[green]Dubbed[/green] {len(manifest.segments)} segments ({manifest.target_lang}) "
        f"-> {output_dir} ({manifest.provider}, {manifest.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_dub(
            manifest,
            speaker_refs=refs,
            compute_wer=eval_wer_sim,
            compute_sim=eval_wer_sim,
            manifest_path=output_dir / "dub_manifest.json",
        )
        table = Table(title=f"Atom 05 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("mix")
def mix_cmd(
    dub_manifest: Annotated[
        Path,
        typer.Argument(help="Path to dub_manifest.json from Atom 05."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for dubbed_audio_48k.wav and aligned_<lang>.json.",
        ),
    ] = Path("work/06_mix"),
    bgm: Annotated[
        Path | None,
        typer.Option("--bgm", help="Optional separated BGM WAV from Atom 02 for ducked mixing."),
    ] = None,
    translated: Annotated[
        Path | None,
        typer.Option("--translated", help="Optional translation_<lang>.json for source text."),
    ] = None,
    target_lufs: Annotated[
        float,
        typer.Option("--target-lufs", help="EBU R128 integrated loudness target (default -14.0)."),
    ] = -14.0,
    bgm_duck_db: Annotated[
        float,
        typer.Option("--bgm-duck-db", help="BGM ducking depth during speech in dB (default -8.0)."),
    ] = -8.0,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run Atom 06 EBU R128 & overlap verification."),
    ] = True,
) -> None:
    """Atom 06: Align dubbed segments, rubberband stretch, duck BGM, and master to -14 LUFS."""
    res = run_mix(
        dub_manifest,
        output_dir,
        bgm_path=bgm,
        translated=translated,
        target_lufs=target_lufs,
        bgm_duck_db=bgm_duck_db,
    )
    console.print(
        f"[green]Mixed[/green] {res.dubbed_audio_path} ({res.duration_sec:.2f}s, "
        f"{res.integrated_lufs} LUFS, peak {res.true_peak_dbtp} dBFS, "
        f"max speed {res.max_speed_ratio:.2f}x, {res.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_mix(res, target_lufs=target_lufs)
        table = Table(title=f"Atom 06 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("detect-subs")
def detect_subs_cmd(
    video_path: Annotated[
        Path,
        typer.Argument(help="Input video path to scan for hardcoded subtitles."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for subtitle_masks.json."),
    ] = Path("work/07_erase"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=f"Detector provider ({', '.join(SUB_DETECTOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    sample_fps: Annotated[
        float,
        typer.Option("--sample-fps", help="Sampling FPS for OCR scanning (default 1.0)."),
    ] = 1.0,
    subs: Annotated[
        bool,
        typer.Option("--subs/--no-subs", help="Scan for hardcoded subtitles (default enabled)."),
    ] = True,
    watermark: Annotated[
        bool,
        typer.Option(
            "--watermark/--no-watermark",
            help="Detect Bilibili official corner watermark (default disabled).",
        ),
    ] = False,
    watermark_box: Annotated[
        str | None,
        typer.Option(
            "--watermark-box",
            help="Optional manual watermark box 'x1,y1,x2,y2' (pixels or 0..1 normalized).",
        ),
    ] = None,
    gt_masks: Annotated[
        Path | None,
        typer.Option("--gt-masks", help="Optional ground-truth subtitle_masks.json for F1/IoU."),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run Atom 07A detection verification."),
    ] = True,
) -> None:
    """Atom 07A: Detect hardcoded subtitles and/or Bilibili official corner watermarks."""
    doc = run_detect_subs(
        video_path,
        output_dir,
        provider=provider,
        sample_fps=sample_fps,
        detect_subtitles=subs,
        detect_watermark=watermark or bool(watermark_box),
        watermark_box=watermark_box,
    )
    sub_cnt = sum(1 for e in doc.events if e.category == "subtitle")
    wm_cnt = sum(1 for e in doc.events if e.category == "watermark")
    dist_cnt = len(doc.events) - sub_cnt - wm_cnt
    wm_str = f" + {wm_cnt} watermark" if doc.watermark_checked else ""
    console.print(
        f"[green]Detected[/green] {sub_cnt} subtitle events{wm_str} "
        f"+ {dist_cnt} protected distractors "
        f"-> {output_dir / 'subtitle_masks.json'} ({doc.provider}, {doc.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_detect_subs(doc, gt_mask_path=gt_masks)
        table = Table(title=f"Atom 07A Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("erase")
def erase_cmd(
    video_path: Annotated[
        Path,
        typer.Argument(help="Input video path containing hardcoded subtitles."),
    ],
    masks_json: Annotated[
        Path | None,
        typer.Option(
            "--masks",
            help="Path to subtitle_masks.json (auto-runs subtitle detection if omitted).",
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for clean_video.mp4."),
    ] = Path("work/07_erase"),
    detect_provider: Annotated[
        str | None,
        typer.Option(
            "--detect-provider",
            help=(
                "Detector provider when --masks omitted "
                f"({', '.join(SUB_DETECTOR_REGISTRY.list_names())})."
            ),
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help=f"Eraser provider ({', '.join(SUB_ERASER_REGISTRY.list_names())}).",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Erasure quality tier: fast (default) | clean (ProPainter)."),
    ] = "fast",
    subs: Annotated[
        bool,
        typer.Option(
            "--subs/--no-subs",
            help="Detect & erase hardcoded subtitles when --masks is omitted (default enabled).",
        ),
    ] = True,
    watermark: Annotated[
        bool,
        typer.Option(
            "--watermark/--no-watermark",
            help="Detect & erase Bilibili official corner watermark (default disabled).",
        ),
    ] = False,
    watermark_provider: Annotated[
        str | None,
        typer.Option(
            "--watermark-provider",
            help=(
                "Optional dedicated eraser for watermarks "
                f"({', '.join(SUB_ERASER_REGISTRY.list_names())}; default follows --mode)."
            ),
        ),
    ] = None,
    watermark_box: Annotated[
        str | None,
        typer.Option(
            "--watermark-box",
            help="Optional manual watermark box 'x1,y1,x2,y2' (pixels or 0..1 normalized).",
        ),
    ] = None,
    gt_clean_video: Annotated[
        Path | None,
        typer.Option("--gt-clean-video", help="Optional clean_video.mp4 for VMAF & PSNR eval."),
    ] = None,
    gt_masks: Annotated[
        Path | None,
        typer.Option("--gt-masks", help="Optional ground-truth subtitle_masks.json for PSNR eval."),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run Atom 07B erasure verification."),
    ] = True,
) -> None:
    """Atom 07B: Erase hardcoded subtitle and/or Bilibili official watermark regions."""
    m = mode.lower()
    if m not in {"fast", "clean"}:
        raise typer.BadParameter("mode must be one of: fast, clean")
    do_wm = watermark or bool(watermark_box)
    if masks_json is not None:
        mask_doc: Path | SubtitleMaskDoc = masks_json
        if do_wm:
            from open_vivid_dub.providers.watermark import detect_watermarks_for_video

            loaded_doc = SubtitleMaskDoc.model_validate_json(masks_json.read_text(encoding="utf-8"))
            wm_events = detect_watermarks_for_video(
                video_path, output_dir, watermark_box=watermark_box
            )
            non_wm = [e for e in loaded_doc.events if e.category != "watermark"]
            mask_doc = loaded_doc.model_copy(
                update={"watermark_checked": True, "events": non_wm + wm_events}
            )
    else:
        mask_doc = run_detect_subs(
            video_path,
            output_dir,
            provider=detect_provider,
            detect_subtitles=subs,
            detect_watermark=do_wm,
            watermark_box=watermark_box,
        )
    res = run_erase(
        video_path,
        mask_doc,
        output_dir,
        provider=provider,
        mode=m,  # type: ignore[arg-type]
        watermark_provider=watermark_provider,
    )
    wm_note = (
        f", watermarks={res.erased_watermarks} via {res.watermark_provider}"
        if res.erased_watermarks > 0
        else ""
    )
    console.print(
        f"[green]Erased[/green] {res.input_video_path} -> {res.clean_video_path} "
        f"({res.provider}:{res.mode}{wm_note}, {res.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_erase(
            res,
            gt_clean_video_path=gt_clean_video,
            gt_mask_path=gt_masks,
        )
        table = Table(title=f"Atom 07B Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("render")
def render_cmd(
    video_path: Annotated[
        Path,
        typer.Argument(help="Clean video (from Atom 07) or source video file."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for final MP4, SRT & ASS."),
    ] = Path("work/08_render"),
    audio: Annotated[
        Path | None,
        typer.Option("--audio", help="Optional dubbed master WAV from Atom 06."),
    ] = None,
    subtitles: Annotated[
        Path | None,
        typer.Option("--subtitles", "-s", help="Optional aligned_<lang>.json or translation JSON."),
    ] = None,
    bilingual: Annotated[
        bool,
        typer.Option("--bilingual/--monolingual", help="Render bilingual target+source subtitles."),
    ] = False,
    burn_subtitles: Annotated[
        bool,
        typer.Option(
            "--burn/--no-burn",
            help="Burn ASS subtitles into frames (default: --no-burn, external SRT/ASS only).",
        ),
    ] = False,
    box_backdrop: Annotated[
        bool,
        typer.Option("--box-backdrop/--no-box-backdrop", help="Use dark translucent subtitle box."),
    ] = False,
    bitrate: Annotated[
        str | None,
        typer.Option("--bitrate", help="Optional target video bitrate (e.g. 2500k, 6M)."),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run Atom 08 A/V sync & ASS hygiene checks."),
    ] = True,
) -> None:
    """Atom 08: Generate resolution-adaptive ASS/SRT and render final dubbed MP4."""
    from open_vivid_dub.schemas import SubtitleStyle

    style = SubtitleStyle(bilingual=bilingual)
    res = run_render(
        video_path,
        output_dir,
        audio_path=audio,
        aligned_doc=subtitles,
        style=style,
        burn_subtitles=burn_subtitles,
        box_backdrop=box_backdrop,
        video_bitrate=bitrate,
    )
    console.print(
        f"[green]Rendered[/green] {res.output_video_path} "
        f"({res.width}x{res.height}, {res.duration_sec:.2f}s, {res.elapsed_sec}s)"
    )

    if verify:
        eval_res = verify_render(res)
        table = Table(title=f"Atom 08 Verification ({eval_res.status.value})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_column("Threshold")
        table.add_column("Status")
        for m in eval_res.metrics:
            val = f"{m.value}{(' ' + m.unit) if m.unit else ''}"
            table.add_row(m.name, val, m.threshold or "—", _status_style(m.status))
        console.print(table)
        if eval_res.status == CheckStatus.FAIL:
            raise typer.Exit(code=1)


@app.command("prepare-publish")
def prepare_publish_cmd(
    platform: Annotated[
        str, typer.Option(help=f"Target platform ({', '.join(PUBLISH_PLATFORMS)}).")
    ],
    metadata_file: Annotated[
        Path, typer.Option("--metadata", help="Publishing metadata JSON file.")
    ],
    output_dir: Annotated[Path, typer.Option("--output", "-o", help="New package directory.")],
    video: Annotated[Path | None, typer.Option(help="Local video to package.")] = None,
    pipeline_result: Annotated[
        Path | None, typer.Option(help="Use video and SRT from an ovd pipeline_result.json.")
    ] = None,
    subtitle: Annotated[
        Path | None, typer.Option(help="Local SRT, overriding any pipeline SRT.")
    ] = None,
    subtitle_language: Annotated[
        str | None, typer.Option(help="Required language tag when including an SRT (e.g. en).")
    ] = None,
    thumbnail: Annotated[Path | None, typer.Option(help="Local thumbnail image.")] = None,
) -> None:
    """Prepare and preflight a publishing package locally; never upload anything."""
    if (video is None) == (pipeline_result is None):
        raise typer.BadParameter("Provide exactly one of --video or --pipeline-result.")

    try:
        metadata = PublishMetadata.model_validate_json(metadata_file.read_bytes())
        if pipeline_result is not None:
            result = PipelineResult.model_validate_json(pipeline_result.read_bytes())
            video = pipeline_result.parent / result.final_video_path
            if subtitle is None and result.srt_path:
                subtitle = pipeline_result.parent / result.srt_path
        assert video is not None
        manifest = prepare_publish_package(
            platform,
            video,
            output_dir,
            metadata=metadata,
            subtitle_path=subtitle,
            subtitle_language=subtitle_language,
            thumbnail_path=thumbnail,
        )
    except PublishPreflightError as exc:
        for check in exc.checks:
            typer.echo(f"{check.severity.upper()} [{check.code}] {check.message}", err=True)
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    typer.echo(f"Package prepared: {output_dir / MANIFEST_FILENAME}")
    for check in manifest.checks:
        typer.echo(f"{check.severity.upper()} [{check.code}] {check.message}")


@app.command("run")
def run_pipeline_cmd(
    source: Annotated[
        str,
        typer.Argument(help="Local video path or URL to localize end-to-end."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output workspace directory for all 8 stages."),
    ] = Path("work/run_output"),
    solution: Annotated[
        str,
        typer.Option(
            "--solution",
            help="Localization mode: full (dub+sub), dub (voice only), or sub (subtitles only).",
        ),
    ] = "full",
    source_lang: Annotated[
        str,
        typer.Option("--source-lang", help="Source language code: zh | en (default: zh)."),
    ] = "zh",
    target_lang: Annotated[
        str,
        typer.Option("--target-lang", "-t", help="Target language code: zh | en (default: en)."),
    ] = "en",
    category: Annotated[
        str,
        typer.Option("--category", "-c", help="Content genre: knowledge | drama | mixed."),
    ] = "knowledge",
    bilingual: Annotated[
        bool,
        typer.Option("--bilingual/--monolingual", help="Render bilingual target+source subtitles."),
    ] = False,
    burn_subtitles: Annotated[
        bool,
        typer.Option(
            "--burn/--no-burn",
            help="Burn ASS subtitles into frames (default: --no-burn, external SRT/ASS only).",
        ),
    ] = False,
    box_backdrop: Annotated[
        bool,
        typer.Option("--box-backdrop/--no-box-backdrop", help="Use translucent box behind subs."),
    ] = False,
    erase_hardsubs: Annotated[
        bool | None,
        typer.Option(
            "--erase-hardsubs/--no-erase-hardsubs",
            help="Override original hard-subtitle erasure (default: auto by solution).",
        ),
    ] = None,
    erase_watermark: Annotated[
        bool,
        typer.Option(
            "--erase-watermark/--no-erase-watermark",
            help="Precisely detect & erase Bilibili official corner watermark (default disabled).",
        ),
    ] = False,
    watermark_provider: Annotated[
        str | None,
        typer.Option(
            "--watermark-provider",
            help=(
                "Optional dedicated eraser for Bilibili watermarks "
                f"({', '.join(SUB_ERASER_REGISTRY.list_names())}; default follows --erase-mode)."
            ),
        ),
    ] = None,
    watermark_box: Annotated[
        str | None,
        typer.Option(
            "--watermark-box",
            help="Optional manual watermark box 'x1,y1,x2,y2' (pixels or 0..1 normalized).",
        ),
    ] = None,
    diarize: Annotated[
        bool,
        typer.Option("--diarize/--no-diarize", help="Enable multi-speaker diarization."),
    ] = True,
    detect_provider: Annotated[
        str | None,
        typer.Option(
            "--detect-provider",
            help=f"Override Atom 07A detector ({', '.join(SUB_DETECTOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    erase_provider: Annotated[
        str | None,
        typer.Option(
            "--erase-provider",
            help=f"Override Atom 07B eraser ({', '.join(SUB_ERASER_REGISTRY.list_names())}).",
        ),
    ] = None,
    erase_mode: Annotated[
        str,
        typer.Option("--erase-mode", help="Atom 07B erasure tier: fast | clean (ProPainter)."),
    ] = "fast",
    glossary_file: Annotated[
        Path | None,
        typer.Option("--glossary", "-g", help="Optional JSON/YAML glossary mapping src->tgt."),
    ] = None,
    skip_separate: Annotated[
        bool,
        typer.Option("--skip-separate/--no-skip-separate", help="Bypass vocal/BGM separation."),
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Reuse completed stage artifacts in output_dir."),
    ] = False,
    bitrate: Annotated[
        str | None,
        typer.Option("--bitrate", help="Optional target render bitrate (e.g. 2500k, 6M)."),
    ] = None,
) -> None:
    """Run the full 8-atom end-to-end video localization pipeline (`full`, `dub`, or `sub`)."""
    import yaml

    sol = solution.lower()
    if sol not in {"full", "dub", "sub"}:
        raise typer.BadParameter("solution must be one of: full, dub, sub")
    cat = category.lower()
    if cat not in {"knowledge", "drama", "mixed"}:
        raise typer.BadParameter("category must be one of: knowledge, drama, mixed")
    emode = erase_mode.lower()
    if emode not in {"fast", "clean"}:
        raise typer.BadParameter("erase-mode must be one of: fast, clean")
    try:
        norm_src = validate_supported_lang(source_lang, default="zh")
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--source-lang") from exc
    try:
        norm_tgt = validate_supported_lang(target_lang, default="en")
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--target-lang") from exc

    glossary: dict[str, str] | None = None
    if glossary_file is not None and glossary_file.exists():
        loaded = yaml.safe_load(glossary_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            glossary = {str(k): str(v) for k, v in loaded.items()}

    def _cli_progress(ev: dict[str, object]) -> None:
        ev_type = str(ev.get("type", ""))
        stage = str(ev.get("stage", ""))
        msg = str(ev.get("message", ""))
        if ev_type == "stage_started":
            console.print(f"[cyan]▶ [{stage}][/cyan] {msg}")
        elif ev_type == "stage_cached":
            console.print(f"[dim]↺ [{stage}][/dim] {msg}")
        elif ev_type == "stage_completed":
            console.print(f"[green]✓ [{stage}][/green] {msg}")

    sol_typed: SolutionMode = sol  # type: ignore[assignment]
    res = run_pipeline(
        source,
        output_dir,
        solution=sol_typed,
        source_lang=norm_src,
        target_lang=norm_tgt,
        category=cat,  # type: ignore[arg-type]
        glossary=glossary,
        diarize=diarize,
        bilingual=bilingual,
        box_backdrop=box_backdrop,
        burn_subtitles=burn_subtitles,
        erase_hardsubs=erase_hardsubs,
        erase_watermark=erase_watermark or bool(watermark_box),
        watermark_provider=watermark_provider,
        watermark_box=watermark_box,
        skip_separate=skip_separate,
        resume=resume,
        video_bitrate=bitrate,
        detect_provider=detect_provider,
        erase_provider=erase_provider,
        erase_mode=emode,  # type: ignore[arg-type]
        progress_callback=_cli_progress,
    )
    sub_line = f"  Subtitles: {res.srt_path}\n" if res.srt_path else ""
    console.print(
        f"[bold green]Pipeline complete ({res.solution})[/bold green] -> {res.final_video_path}\n"
        f"{sub_line}"
        f"  Steps: {' -> '.join(res.steps_executed)}\n"
        f"  Elapsed: {res.total_elapsed_sec:.2f}s | Est. API Cost: ¥{res.estimated_cost_cny:.4f}"
    )


@app.command("ui")
def ui_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address (default 127.0.0.1)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Bind port (default 8765)."),
    ] = 8765,
    work_dir: Annotated[
        Path | None,
        typer.Option("--work-dir", help="Workspace directory storing projects (default ./work)."),
    ] = None,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Automatically open the local Web UI in browser."),
    ] = True,
    dev: Annotated[
        bool,
        typer.Option("--dev", help="API-only mode for pairing with Vite dev server."),
    ] = False,
) -> None:
    """Launch the local OpenVividDub Studio Web UI (FastAPI + React)."""
    import threading
    import webbrowser

    try:
        import uvicorn
    except ImportError as exc:
        console.print(
            "[red]Missing UI dependencies.[/red] Install them with:\n"
            "  [bold]uv sync --extra ui[/bold]"
        )
        raise typer.Exit(code=1) from exc

    from open_vivid_dub.server.app import create_app

    resolved_work = (work_dir or get_settings().work_dir).resolve()
    resolved_work.mkdir(parents=True, exist_ok=True)
    fastapi_app = create_app(work_dir=resolved_work, serve_static=not dev)
    url = f"http://{host}:{port}"
    console.print(
        f"[bold green]OpenVividDub Studio[/bold green] listening at [link={url}]{url}[/link]\n"
        f"  Workspace: {resolved_work}"
    )
    if open_browser and not dev:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


@bench_app.command("list")
def bench_list_cmd(
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
) -> None:
    """List all configured benchmark cases and their media/ground-truth readiness."""
    cases = discover_cases(benchmarks_dir)
    table = Table(title=f"Benchmark Cases ({len(cases)})")
    table.add_column("Case ID", style="cyan")
    table.add_column("Category")
    table.add_column("Tier")
    table.add_column("Aspect")
    table.add_column("Input Ready")
    table.add_column("Ground Truth Present")

    for c in cases:
        gt_list = ", ".join(sorted(c.ground_truth_files)) or "—"
        table.add_row(
            c.spec.id,
            c.spec.category,
            c.spec.tier,
            c.spec.aspect_ratio,
            "[green]YES[/green]" if c.is_ready else "[yellow]NO[/yellow]",
            gt_list,
        )
    console.print(table)


@bench_app.command("init-smoke")
def bench_init_smoke_cmd(
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
) -> None:
    """Create a tiny 3-second local synthetic smoke case (`tc00_smoke`) for offline CI."""
    case_dir = benchmarks_dir / "cases" / "tc00_smoke"
    case_dir.mkdir(parents=True, exist_ok=True)
    video_path = create_synthetic_video(case_dir / "input.mp4", duration_sec=3.0)
    case_yaml = case_dir / "case.yaml"
    if not case_yaml.exists():
        case_yaml.write_text(
            "id: tc00_smoke\n"
            "title: Synthetic 3s Offline Smoke Fixture\n"
            "category: knowledge\n"
            'aspect_ratio: "16:9"\n'
            "source_lang: zh\n"
            "target_langs: [en]\n"
            "tier: B_synthetic\n"
            "notes: Auto-generated offline FFmpeg fixture for pipeline smoke testing.\n",
            encoding="utf-8",
        )
    console.print(f"[green]Smoke fixture ready:[/green] {video_path}")


@bench_app.command("fetch")
def bench_fetch_cmd(
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
    tier: Annotated[
        str,
        typer.Option(
            "--tier", "-t", help="Dataset tier to build: L0 (smoke), L1 (dev), L2 (full)."
        ),
    ] = "L1",
) -> None:
    """Download open dataset slices and synthesize tiered ground-truth benchmark cases."""
    tier_upper = tier.upper()
    if tier_upper not in {"L0", "L1", "L2"}:
        raise typer.BadParameter("tier must be one of: L0, L1, L2")
    typed_tier: TierName = tier_upper  # type: ignore[assignment]
    console.print(
        f"[cyan]Fetching tier {typed_tier} slices & building ground-truth cases...[/cyan]"
    )
    built = fetch_tier(benchmarks_dir, tier=typed_tier)
    for name, path in built.items():
        console.print(f"  [green]READY[/green] {name}: {path}")


@bench_app.command("fetch-l2")
def bench_fetch_l2_cmd(
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            "-s",
            help=f"Specific L2 source(s). Available: {', '.join(L2_SOURCES)}",
        ),
    ] = None,
) -> None:
    """Download L2 authoritative Chinese pools (~24+ hours total across 6 open datasets)."""
    chosen = source or list(L2_SOURCES)
    console.print(f"[cyan]Fetching L2 authoritative sources: {', '.join(chosen)}[/cyan]")
    built = fetch_l2_sources(benchmarks_dir, sources=chosen)
    for name, path in built.items():
        console.print(f"  [green]READY[/green] {name}: {path}")


@bench_app.command("stats")
def bench_stats_cmd(
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
) -> None:
    """Summarize audio/video duration, sentence counts, scenarios, and ground-truth coverage."""
    import json

    cases = discover_cases(benchmarks_dir)
    ready_cases = [c for c in cases if c.is_ready and c.spec.id != "tc00_smoke"]
    tot_dur = 0.0
    tot_segs = 0
    tot_chars = 0
    tot_en_words = 0
    tot_masks = 0

    table = Table(title="OpenVividDub Benchmark Coverage Stats")
    table.add_column("Case ID", style="cyan")
    table.add_column("Category")
    table.add_column("Aspect")
    table.add_column("Dur (s)", justify="right")
    table.add_column("Segs", justify="right")
    table.add_column("ZH Chars", justify="right")
    table.add_column("Spks", justify="right")
    table.add_column("GT Coverage")

    for c in ready_cases:
        dur = 0.0
        segs = 0
        chars = 0
        spks = c.spec.expected_speakers
        if "transcript" in c.ground_truth_files:
            t_data = json.loads(c.ground_truth_files["transcript"].read_text(encoding="utf-8"))
            dur = float(t_data.get("duration_sec", 0.0))
            seg_list = t_data.get("segments", [])
            segs = len(seg_list)
            chars = sum(len(s.get("text", "")) for s in seg_list)
            spks = len({s.get("speaker_id", "S0") for s in seg_list})
        if "translation_en" in c.ground_truth_files:
            tr_data = json.loads(c.ground_truth_files["translation_en"].read_text(encoding="utf-8"))
            tot_en_words += sum(
                len(s.get("translated_text", "").split())
                for s in tr_data.get("segments", [])
                if s.get("translated_text", "").strip()
            )
        if "subtitle_masks" in c.ground_truth_files:
            m_data = json.loads(c.ground_truth_files["subtitle_masks"].read_text(encoding="utf-8"))
            tot_masks += len(m_data.get("events", []))

        tot_dur += dur
        tot_segs += segs
        tot_chars += chars
        table.add_row(
            c.spec.id,
            c.spec.category,
            c.spec.aspect_ratio,
            f"{dur:.1f}",
            str(segs),
            str(chars),
            str(spks),
            ", ".join(sorted(c.ground_truth_files)) or "—",
        )

    console.print(table)
    console.print(
        f"[bold]End-to-End Video Cases:[/bold] {len(ready_cases)} ready | "
        f"{tot_dur:.1f}s ({tot_dur / 60:.1f} min) | {tot_segs} segs | "
        f"{tot_chars} ZH chars | {tot_en_words} EN ref words | {tot_masks} mask events"
    )

    datasets_dir = benchmarks_dir / "datasets"
    if datasets_dir.exists():
        pool_hours = 0.0
        pool_items = 0
        for mf in sorted(datasets_dir.glob("*/manifest.json")):
            meta = json.loads(mf.read_text(encoding="utf-8"))
            cnt = int(meta.get("count", 0))
            hrs = float(meta.get("total_hours", 0.0))
            if hrs == 0.0 and meta.get("total_duration_sec"):
                hrs = float(meta["total_duration_sec"]) / 3600.0
            pool_hours += hrs
            pool_items += cnt
            hrs_str = f" | {hrs:.2f}h" if hrs > 0 else ""
            console.print(
                f"  [green]Pool[/green] {mf.parent.name}: "
                f"{cnt} items{hrs_str} ({meta.get('dataset', '')})"
            )
        console.print(
            f"[bold]Total Audio/Video Pool Coverage:[/bold] "
            f"{pool_items} items | {pool_hours + tot_dur / 3600.0:.2f} hours combined"
        )


@bench_app.command("import")
def bench_import_cmd(
    dataset: Annotated[
        str,
        typer.Argument(help="Dataset type to import: ch-sims | bovtext | bstc"),
    ],
    source_dir: Annotated[
        Path,
        typer.Argument(help="Local directory containing the downloaded dataset."),
    ],
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
    vtlayout_csv: Annotated[
        Path | None,
        typer.Option(
            "--vtlayout-csv", help="Optional TencentARC/VTLayout category CSV for BOVText."
        ),
    ] = None,
    max_items: Annotated[
        int,
        typer.Option("--max-items", "-n", help="Maximum clips/talks to import."),
    ] = 20,
) -> None:
    """Import downloaded OpenDataLab Chinese datasets (CH-SIMS, BOVText, BSTC) into benchmarks."""
    ds = dataset.lower()
    if ds == "ch-sims":
        paths = import_ch_sims(source_dir, benchmarks_dir, max_clips=max_items)
        console.print(f"[green]Imported {len(paths)} CH-SIMS clips.[/green]")
    elif ds == "bovtext":
        mf = import_bovtext(
            source_dir, benchmarks_dir, vtlayout_csv=vtlayout_csv, max_videos=max_items
        )
        console.print(f"[green]Imported BOVText manifest:[/green] {mf}")
    elif ds == "bstc":
        mf = import_bstc(source_dir, benchmarks_dir, max_talks=max_items)
        console.print(f"[green]Imported BSTC manifest:[/green] {mf}")
    else:
        raise typer.BadParameter("dataset must be one of: ch-sims, bovtext, bstc")


@bench_app.command("run")
def bench_run_cmd(
    benchmarks_dir: Annotated[
        Path,
        typer.Option("--dir", "-d", help="Path to benchmarks root directory."),
    ] = Path("benchmarks"),
    case: Annotated[
        list[str] | None,
        typer.Option("--case", "-c", help="Run specific case ID(s). Omit to run all."),
    ] = None,
    atom: Annotated[
        list[str] | None,
        typer.Option(
            "--atom",
            "-a",
            help=f"Atom(s) to evaluate. Implemented: {', '.join(IMPLEMENTED_ATOMS)}",
        ),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Previous summary.json for regression diff."),
    ] = None,
    separator_provider: Annotated[
        str | None,
        typer.Option(
            "--separator-provider",
            help=f"Override Atom 02 separator ({', '.join(SEPARATOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    asr_provider: Annotated[
        str | None,
        typer.Option(
            "--asr-provider",
            help=f"Override Atom 03 ASR ({', '.join(TRANSCRIBER_REGISTRY.list_names())}).",
        ),
    ] = None,
    translate_provider: Annotated[
        str | None,
        typer.Option(
            "--translate-provider",
            help=f"Override Atom 04 translator ({', '.join(TRANSLATOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    translate_model: Annotated[
        str | None,
        typer.Option("--translate-model", help="Override Atom 04 LLM model ID."),
    ] = None,
    dub_provider: Annotated[
        str | None,
        typer.Option(
            "--dub-provider",
            help=f"Override Atom 05 dubber ({', '.join(DUBBER_REGISTRY.list_names())}).",
        ),
    ] = None,
    dub_model: Annotated[
        str | None,
        typer.Option("--dub-model", help="Override Atom 05 HuggingFace TTS model ID."),
    ] = None,
    detect_provider: Annotated[
        str | None,
        typer.Option(
            "--detect-provider",
            help=f"Override Atom 07A detector ({', '.join(SUB_DETECTOR_REGISTRY.list_names())}).",
        ),
    ] = None,
    erase_provider: Annotated[
        str | None,
        typer.Option(
            "--erase-provider",
            help=f"Override Atom 07B eraser ({', '.join(SUB_ERASER_REGISTRY.list_names())}).",
        ),
    ] = None,
    diarize: Annotated[
        bool,
        typer.Option("--diarize/--no-diarize", help="Enable Pyannote diarization in Atom 03."),
    ] = True,
    llm_judge: Annotated[
        bool,
        typer.Option(
            "--llm-judge/--no-llm-judge",
            help="Run live cross-family GEMBA-MQM judge during Atom 04 benchmark.",
        ),
    ] = False,
    dub_eval: Annotated[
        bool,
        typer.Option(
            "--dub-eval/--no-dub-eval",
            help="Compute local round-trip ASR WER & WeSpeaker SIM during Atom 05 benchmark.",
        ),
    ] = True,
) -> None:
    """Run automated verification over ready benchmark cases and write report.md."""
    summary, json_path, md_path = run_benchmark(
        benchmarks_dir,
        case_ids=case,
        atoms=atom,
        baseline_summary_path=baseline,
        separator_provider=separator_provider,
        asr_provider=asr_provider,
        translate_provider=translate_provider,
        translate_model=translate_model,
        dub_provider=dub_provider,
        dub_model=dub_model,
        detect_provider=detect_provider,
        erase_provider=erase_provider,
        diarize=diarize,
        enable_llm_judge=llm_judge,
        dub_eval_wer_sim=dub_eval,
    )
    console.print(
        f"Benchmark run [cyan]{summary.run_id}[/cyan] finished: "
        f"{_status_style(summary.overall_status)} ({summary.total_elapsed_sec:.2f}s)"
    )
    console.print(f"  JSON: {json_path}")
    console.print(f"  Report: {md_path}")
    if summary.overall_status == CheckStatus.FAIL:
        raise typer.Exit(code=1)
