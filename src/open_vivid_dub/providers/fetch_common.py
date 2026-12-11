"""Shared multi-platform HTTP, auth cookie, stream selection, and muxing utilities."""

from __future__ import annotations

import http.cookiejar
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from open_vivid_dub.config import get_settings
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    FetchAuthState,
    FetchResult,
    MediaInfo,
    RemoteAudioStream,
    RemoteVideoStream,
    VideoSniffResult,
)

DEFAULT_FETCH_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

STANDARD_QUALITY_ALIASES: dict[str, int] = {
    "8k": 127,
    "dolby": 126,
    "hdr": 125,
    "4k": 120,
    "1440p": 118,
    "1080p60": 116,
    "1080p+": 112,
    "1080p": 80,
    "720p60": 74,
    "720p": 64,
    "480p": 32,
    "360p": 16,
}

STANDARD_QUALITY_LABELS: dict[int, str] = {
    127: "8K",
    126: "Dolby Vision",
    125: "HDR",
    120: "4K",
    118: "1440P",
    116: "1080P60",
    112: "1080P+",
    80: "1080P",
    74: "720P60",
    64: "720P",
    32: "480P",
    16: "360P",
}


@dataclass(frozen=True)
class ResolvedAuth:
    """Resolved non-serialized authentication state for one fetch session."""

    cookies: dict[str, str]
    source: str
    warning: str | None = None
    cookie_file_for_ytdlp: Path | None = None
    browser_for_ytdlp: str | None = None


def domain_matches(cookie_domain: str, allowed_domains: tuple[str, ...]) -> bool:
    """Return True if a cookie's domain matches any suffix in `allowed_domains`."""
    if not allowed_domains:
        return True
    norm = cookie_domain.lower().lstrip(".")
    for dom in allowed_domains:
        target = dom.lower().lstrip(".")
        if norm == target or norm.endswith(f".{target}"):
            return True
    return False


def parse_netscape_cookies(path: Path, *, domains: tuple[str, ...] = ()) -> dict[str, str]:
    """Load Netscape `cookies.txt` filtered to `domains`."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Cookies file not found: {resolved}")
    jar = http.cookiejar.MozillaCookieJar()
    jar.load(str(resolved), ignore_discard=True, ignore_expires=True)
    cookies: dict[str, str] = {}
    for cookie in jar:
        if domain_matches(cookie.domain, domains) and cookie.value is not None:
            cookies[cookie.name] = cookie.value
    return cookies


def parse_cookie_string(raw: str) -> dict[str, str]:
    """Parse a raw HTTP `Cookie:` header string into a dict."""
    text = raw.strip()
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1].strip()
    cookies: dict[str, str] = {}
    for part in text.split(";"):
        piece = part.strip()
        if "=" not in piece:
            continue
        key, val = piece.split("=", 1)
        k = key.strip()
        v = val.strip()
        if k:
            cookies[k] = v
    return cookies


def extract_browser_cookies(browser_spec: str, *, domains: tuple[str, ...] = ()) -> dict[str, str]:
    """Extract browser cookies via `yt_dlp` filtered to `domains`."""
    from yt_dlp.cookies import extract_cookies_from_browser  # type: ignore[import-untyped]

    parts = browser_spec.split(":", 1)
    browser_name = parts[0].strip().lower()
    profile = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    jar = extract_cookies_from_browser(browser_name, profile=profile)
    cookies: dict[str, str] = {}
    for cookie in jar:
        if domain_matches(cookie.domain, domains) and cookie.value is not None:
            cookies[cookie.name] = cookie.value
    return cookies


def resolve_fetch_auth(
    *,
    cookie_domains: tuple[str, ...] = (),
    session_cookie_keys: tuple[str, ...] = (),
    cookies_file: Path | None = None,
    cookie_string: str | None = None,
    cookies_from_browser: str | None = "auto",
    strict_auth: bool = False,
) -> ResolvedAuth:
    """Resolve auth cookies with priority: `cookies_file > cookie_string > browser > guest`."""
    settings = get_settings()
    eff_file = cookies_file or settings.fetch_cookies_file
    if eff_file is not None:
        parsed = parse_netscape_cookies(eff_file, domains=cookie_domains)
        return ResolvedAuth(
            cookies=parsed,
            source="cookies_file",
            cookie_file_for_ytdlp=eff_file.expanduser().resolve(),
        )

    eff_cookie = cookie_string if cookie_string is not None else settings.fetch_cookie
    if eff_cookie and eff_cookie.strip():
        return ResolvedAuth(cookies=parse_cookie_string(eff_cookie), source="cookie_string")

    if cookies_from_browser == "auto":
        eff_browser = settings.fetch_cookies_from_browser
    else:
        eff_browser = cookies_from_browser

    if eff_browser and eff_browser.strip().lower() not in {"none", "off", "false", "guest"}:
        spec = eff_browser.strip()
        try:
            parsed = extract_browser_cookies(spec, domains=cookie_domains)
            if session_cookie_keys and not any(parsed.get(k) for k in session_cookie_keys):
                return ResolvedAuth(
                    cookies=parsed,
                    source=f"browser:{spec}",
                    warning=(
                        f"Read cookies from {spec}, but no active login session cookie was found; "
                        "using guest access (higher resolutions may be locked)."
                    ),
                    browser_for_ytdlp=spec,
                )
            return ResolvedAuth(
                cookies=parsed,
                source=f"browser:{spec}",
                browser_for_ytdlp=spec,
            )
        except Exception as exc:
            msg = (
                f"Could not read {spec} cookies ({type(exc).__name__}); "
                "fell back to guest mode. Grant Terminal Full Disk Access "
                "or pass --cookies / --cookie for authenticated quality."
            )
            if strict_auth:
                raise RuntimeError(msg) from exc
            return ResolvedAuth(cookies={}, source="guest", warning=msg)

    return ResolvedAuth(cookies={}, source="guest")


def _dedupe_cookie_domains(cookie_domains: tuple[str, ...]) -> tuple[str, ...]:
    """Collapse redundant dot/bare domain aliases (e.g. `.bilibili.com` and `bilibili.com`)."""
    if not cookie_domains:
        return ("",)
    by_host: dict[str, str] = {}
    for raw in cookie_domains:
        dom = raw.strip()
        if not dom:
            continue
        host = dom.lower().lstrip(".")
        # Prefer leading-dot wildcard when both `.example.com` and `example.com` appear.
        if host not in by_host or dom.startswith("."):
            by_host[host] = dom
    return tuple(by_host.values()) or ("",)


def build_http_client(
    cookies: dict[str, str],
    *,
    cookie_domains: tuple[str, ...] = (),
    headers: dict[str, str] | None = None,
    proxy: str | None = None,
    timeout: float = 20.0,
) -> httpx.Client:
    """Create a configured `httpx.Client` with proxy and domain cookie preloading."""
    eff_proxy = proxy if proxy is not None else get_settings().fetch_proxy
    merged_headers = {"User-Agent": DEFAULT_FETCH_USER_AGENT, **(headers or {})}
    kwargs: dict[str, Any] = {
        "headers": merged_headers,
        "follow_redirects": True,
        "timeout": timeout,
    }
    if eff_proxy is not None:
        cleaned_proxy = eff_proxy.strip()
        kwargs["trust_env"] = False
        if cleaned_proxy and cleaned_proxy.lower() not in {"direct", "none"}:
            kwargs["proxy"] = cleaned_proxy
    else:
        kwargs["trust_env"] = True

    client = httpx.Client(**kwargs)
    domains = _dedupe_cookie_domains(cookie_domains)
    for k, v in cookies.items():
        for dom in domains:
            if dom:
                client.cookies.set(k, v, domain=dom)
            else:
                client.cookies.set(k, v)
    return client


def write_temp_netscape_cookies(cookies: dict[str, str], *, domain: str) -> Path:
    """Materialize an in-memory cookie dict to a private 0600 Netscape temp file."""
    fd, raw_path = tempfile.mkstemp(prefix="ovd_fetch_", suffix=".txt")
    path = Path(raw_path)
    lines = ["# Netscape HTTP Cookie File"]
    for name, value in cookies.items():
        lines.append(f"{domain}\tTRUE\t/\tFALSE\t0\t{name}\t{value}")
    with open(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    path.chmod(0o600)
    return path


def sanitize_filename(name: str, *, default: str = "remote_video", max_len: int = 80) -> str:
    """Convert an arbitrary media title into a safe cross-platform filename stem."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name).strip().strip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return default
    if len(cleaned) > max_len:
        return cleaned[:max_len].rstrip(" ._")
    return cleaned


def normalize_video_codec(codecs_raw: str) -> str:
    """Normalize codec strings (`avc1...`, `hev1...`, `av01...`, `vp09...`) to family names."""
    low = codecs_raw.lower()
    if low.startswith(("avc", "h264")):
        return "avc"
    if low.startswith(("hev", "hvc", "hevc")):
        return "hevc"
    if low.startswith(("av01", "av1")):
        return "av1"
    if low.startswith(("vp09", "vp9")):
        return "vp9"
    return low.split(".")[0] or "unknown"


def parse_fps(rate_str: object) -> float:
    """Parse rational/float FPS values like `'30000/1001'` or `'25'`."""
    if rate_str is None:
        return 0.0
    s = str(rate_str).strip()
    if not s or s in {"0/0", "N/A"}:
        return 0.0
    try:
        return round(float(Fraction(s)), 3)
    except (ValueError, ZeroDivisionError):
        return 0.0


def parse_quality_target(quality: str | int, aliases: dict[str, int] | None = None) -> int:
    """Resolve `'best'`, `'1080p'`, or numeric quality strings to an integer quality ID."""
    if isinstance(quality, int):
        return quality
    eff_aliases = (
        {k.strip().lower(): v for k, v in aliases.items()}
        if aliases is not None
        else STANDARD_QUALITY_ALIASES
    )
    q = quality.strip().lower()
    if q in {"best", "max", "highest", "auto"}:
        return 999
    if q in eff_aliases:
        return eff_aliases[q]
    if q.isdigit():
        return int(q)
    raise ValueError(
        f"Unsupported quality '{quality}'. "
        f"Use 'best', one of {sorted(eff_aliases)}, or a numeric quality ID."
    )


def select_video_stream(
    streams: list[RemoteVideoStream],
    *,
    requested_qn: int,
    codec: Literal["auto", "avc", "hevc", "av1"],
) -> RemoteVideoStream:
    """Choose best matching video stream honoring quality cap and codec preference."""
    if not streams:
        raise RuntimeError("No video streams available.")

    unlocked_qns = sorted({s.quality_id for s in streams}, reverse=True)
    if requested_qn == 999:
        target_qn = unlocked_qns[0]
    else:
        le = [q for q in unlocked_qns if q <= requested_qn]
        target_qn = le[0] if le else unlocked_qns[-1]

    candidates = [s for s in streams if s.quality_id == target_qn]
    if codec != "auto":
        matched = [s for s in candidates if s.codec == codec]
        if matched:
            candidates = matched

    codec_rank = {"avc": 0, "hevc": 1, "av1": 2, "vp9": 3}
    if codec != "auto":
        codec_rank[codec] = -1

    return sorted(
        candidates,
        key=lambda s: (codec_rank.get(s.codec, 4), -s.bandwidth_bps, -s.fps),
    )[0]


def select_audio_stream(
    streams: list[RemoteAudioStream],
    *,
    preferred_ids: tuple[str, ...] = ("30280", "30232", "30216"),
) -> RemoteAudioStream | None:
    """Choose best compatible audio stream (preferring standard AAC for MP4 muxing)."""
    if not streams:
        return None
    preferred = [s for s in streams if s.audio_id in preferred_ids]
    pool = preferred or streams
    return sorted(pool, key=lambda s: (s.bandwidth_bps, s.audio_id), reverse=True)[0]


def compute_quality_degradation(
    *,
    requested_quality: str | int,
    requested_qn: int,
    selected_qn: int,
    accept_qualities: list[int],
    auth_state: FetchAuthState,
    quality_labels: dict[int, str] | None = None,
    vip_threshold_qn: int = 112,
) -> tuple[bool, str | None]:
    """Detect whether returned quality is below requested/declared quality and explain why."""
    labels = quality_labels or STANDARD_QUALITY_LABELS
    max_accept = max(accept_qualities) if accept_qualities else selected_qn
    effective_target = max_accept if requested_qn == 999 else min(requested_qn, max_accept)
    if selected_qn >= effective_target:
        return False, None

    got_label = labels.get(selected_qn, f"qn={selected_qn}")
    want_label = (
        labels.get(effective_target, f"qn={effective_target}")
        if str(requested_quality).lower() == "best"
        else str(requested_quality)
    )
    if auth_state == "guest":
        return (
            True,
            f"Requested {want_label} but guest mode is capped at {got_label}. "
            "Provide browser/file cookies to unlock higher qualities.",
        )
    if auth_state == "logged_in" and effective_target >= vip_threshold_qn:
        return (
            True,
            f"Requested {want_label} which requires platform VIP membership; selected {got_label}.",
        )
    return True, f"Requested {want_label} unavailable for this stream; selected {got_label}."


def download_with_failover(
    client: httpx.Client,
    urls: list[str],
    dest: Path,
    *,
    headers: dict[str, str] | None = None,
    max_attempts_per_url: int = 2,
) -> None:
    """Stream-download `dest` using `.part` Range resume and automatic mirror failover."""
    if not urls:
        raise RuntimeError(f"No download URLs available for {dest.name}.")

    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None

    for url in urls:
        for attempt in range(max_attempts_per_url):
            try:
                existing = part.stat().st_size if part.exists() else 0
                req_headers = dict(headers or {})
                if existing > 0:
                    req_headers["Range"] = f"bytes={existing}-"
                with client.stream("GET", url, headers=req_headers) as resp:
                    if resp.status_code == 416:
                        part.replace(dest)
                        return
                    resp.raise_for_status()
                    mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
                    with part.open(mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=256 * 1024):
                            if chunk:
                                fh.write(chunk)
                part.replace(dest)
                return
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {dest.name} across {len(urls)} URL(s): {last_err}")


def mux_av_streams(video_path: Path, audio_path: Path | None, output_path: Path) -> None:
    """Losslessly remux separate DASH video/audio streams into `output_path` via FFmpeg."""
    ffmpeg_bin = resolve_ffmpeg()
    cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(video_path)]
    if audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    cmd.extend(["-c", "copy", "-movflags", "+faststart", str(output_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip()[-800:]
        raise RuntimeError(f"FFmpeg mux failed (exit {proc.returncode}): {tail}")


def srt_from_cues(cues: list[tuple[float, float, str]]) -> str:
    """Format `(start_sec, end_sec, text)` tuples into an SRT subtitle string."""

    def _fmt(sec: float) -> str:
        ms = max(0, int(round(sec * 1000)))
        h, rem = divmod(ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, ms_rem = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms_rem:03d}"

    blocks: list[str] = []
    for idx, (start, end, text) in enumerate(cues, start=1):
        clean = text.strip()
        if not clean:
            continue
        blocks.append(f"{idx}\n{_fmt(start)} --> {_fmt(max(end, start + 0.05))}\n{clean}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def safe_probe_media(path: Path, *, source_uri: str) -> MediaInfo | None:
    """Best-effort `probe_media` call returning None if `ffprobe` fails."""
    from open_vivid_dub.atoms.ingest import probe_media

    try:
        return probe_media(path, source_uri=source_uri)
    except Exception:
        return None


def infer_cookie_domain_for_url(url: str) -> str:
    """Derive a default cookie domain (e.g. `.youtube.com`) from an HTTP(S) URL."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return ".localhost"
    parts = host.split(".")
    if len(parts) >= 2:
        return f".{'.'.join(parts[-2:])}"
    return host


def apply_ytdlp_auth_and_proxy(
    ydl_opts: dict[str, Any],
    *,
    url: str,
    auth: ResolvedAuth | None = None,
    cookie_domain: str | None = None,
    proxy: str | None = None,
) -> Path | None:
    """Apply resolved auth cookies & proxy config to a `yt_dlp` options dict."""
    eff_proxy = proxy if proxy is not None else get_settings().fetch_proxy
    if eff_proxy is not None:
        ydl_opts["proxy"] = (
            "" if eff_proxy.strip().lower() in {"", "direct", "none"} else eff_proxy
        )

    eff_auth = auth or ResolvedAuth(cookies={}, source="guest")
    if eff_auth.cookie_file_for_ytdlp is not None:
        ydl_opts["cookiefile"] = str(eff_auth.cookie_file_for_ytdlp)
        return None
    if eff_auth.browser_for_ytdlp is not None:
        parts = eff_auth.browser_for_ytdlp.split(":", 1)
        prof = parts[1] if len(parts) > 1 else None
        ydl_opts["cookiesfrombrowser"] = (parts[0], prof, None, None)
        return None
    if eff_auth.cookies:
        dom = cookie_domain or infer_cookie_domain_for_url(url)
        temp_cookie_file = write_temp_netscape_cookies(eff_auth.cookies, domain=dom)
        ydl_opts["cookiefile"] = str(temp_cookie_file)
        return temp_cookie_file
    return None


def _build_ytdlp_format_selector(
    qn: int,
    *,
    codec: Literal["auto", "avc", "hevc", "av1"] = "auto",
    audio_only: bool = False,
) -> str:
    if audio_only:
        return "bestaudio[ext=m4a]/bestaudio/best"
    height_cap = {
        127: 4320,
        120: 2160,
        118: 1440,
        116: 1080,
        112: 1080,
        80: 1080,
        74: 720,
        64: 720,
        32: 480,
        16: 360,
    }.get(qn)
    codec_expr = {
        "avc": "[vcodec^=avc]",
        "hevc": "[vcodec~='^(hev|hvc|hevc)']",
        "av1": "[vcodec^=av01]",
    }.get(codec, "")
    if height_cap and codec_expr:
        return (
            f"bestvideo[height<={height_cap}]{codec_expr}+bestaudio/"
            f"bestvideo[height<={height_cap}]+bestaudio/"
            f"best[height<={height_cap}]/best"
        )
    if height_cap:
        return f"bestvideo[height<={height_cap}]+bestaudio/best[height<={height_cap}]/best"
    if codec_expr:
        return (
            f"bestvideo{codec_expr}+bestaudio/"
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
        )
    return "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"


def download_ytdlp_media(
    url: str,
    output_dir: Path,
    *,
    platform: str = "generic",
    provider: str = "yt_dlp",
    auth: ResolvedAuth | None = None,
    cookie_domain: str | None = None,
    quality: str | int = "best",
    quality_aliases: dict[str, int] | None = None,
    codec: Literal["auto", "avc", "hevc", "av1"] = "auto",
    audio_only: bool = False,
    download_cover: bool = False,
    download_subtitles: bool = False,
    filename_stem: str | None = None,
    proxy: str | None = None,
    sniff_res: VideoSniffResult | None = None,
    t0: float | None = None,
) -> FetchResult:
    """Download media via `yt-dlp` and wrap output into a standardized `FetchResult`."""
    try:
        import yt_dlp  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run `uv sync` first.") from exc

    start_ts = t0 if t0 is not None else time.perf_counter()
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_auth = auth or ResolvedAuth(cookies={}, source="guest")

    stem = filename_stem or "%(title).80B [%(id)s]"
    outtmpl = str(out_dir / f"{stem}.%(ext)s")
    qn = 999 if audio_only else parse_quality_target(quality, quality_aliases)
    fmt = _build_ytdlp_format_selector(qn, codec=codec, audio_only=audio_only)

    ydl_opts: dict[str, Any] = {
        "outtmpl": outtmpl,
        "format": fmt,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "writethumbnail": download_cover,
        "writesubtitles": download_subtitles,
    }
    if not audio_only:
        ydl_opts["merge_output_format"] = "mp4"

    temp_cookie_file = apply_ytdlp_auth_and_proxy(
        ydl_opts,
        url=url,
        auth=eff_auth,
        cookie_domain=cookie_domain,
        proxy=proxy,
    )
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded = Path(ydl.prepare_filename(info))
            if not downloaded.exists() and not audio_only:
                mp4_cand = downloaded.with_suffix(".mp4")
                if mp4_cand.exists():
                    downloaded = mp4_cand
            if not downloaded.exists():
                candidates = sorted(
                    p
                    for p in out_dir.iterdir()
                    if p.is_file() and p.suffix in {".mp4", ".m4a", ".mkv", ".webm", ".flv"}
                )
                if not candidates:
                    raise RuntimeError(f"yt-dlp produced no media file in {out_dir}")
                downloaded = candidates[0]
    finally:
        if temp_cookie_file is not None and temp_cookie_file.exists():
            temp_cookie_file.unlink()

    cover_path_str: str | None = None
    if download_cover:
        img_exts = {".jpg", ".jpeg", ".png", ".webp"}
        img_cands = sorted(
            p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts
        )
        matching = [p for p in img_cands if p.stem == downloaded.stem]
        chosen_cover = matching[0] if matching else (img_cands[0] if img_cands else None)
        if chosen_cover is not None:
            cover_path_str = str(chosen_cover.resolve())

    subtitle_paths: list[str] = []
    if download_subtitles:
        sub_exts = {".srt", ".vtt"}
        subtitle_paths = [
            str(p.resolve())
            for p in sorted(out_dir.iterdir())
            if p.is_file() and p.suffix.lower() in sub_exts
        ]

    media_info = safe_probe_media(downloaded, source_uri=url)
    elapsed = round(time.perf_counter() - start_ts, 3)
    video_id = str(info.get("id") or (sniff_res.video_id if sniff_res else ""))
    title = str(info.get("title") or (sniff_res.title if sniff_res else downloaded.stem))
    result = FetchResult(
        platform=platform,
        provider=provider,
        source_input=url,
        resolved_url=sniff_res.resolved_url if sniff_res else url,
        video_id=video_id,
        part_id=sniff_res.part_id if sniff_res else "",
        part_number=sniff_res.part_number if sniff_res else 1,
        title=title,
        auth_state=sniff_res.auth_state if sniff_res else "guest",
        auth_source=eff_auth.source,
        auth_warning=eff_auth.warning,
        requested_quality=str(quality),
        selected_quality_label=str(info.get("format_note") or info.get("resolution") or ""),
        selected_video_codec=info.get("vcodec"),
        selected_audio_codec=info.get("acodec"),
        audio_only=audio_only,
        output_path=str(downloaded.resolve()),
        cover_path=cover_path_str,
        subtitle_paths=subtitle_paths,
        file_size_bytes=downloaded.stat().st_size,
        media_info=media_info,
        sniff_result=sniff_res,
        elapsed_sec=elapsed,
    )
    (out_dir / "fetch_result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
