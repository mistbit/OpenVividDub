"""Generic `yt-dlp` video fetcher supporting YouTube, Vimeo, TED, and public URLs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from open_vivid_dub.providers.base import BaseVideoFetcher
from open_vivid_dub.providers.fetch_common import (
    STANDARD_QUALITY_LABELS,
    apply_ytdlp_auth_and_proxy,
    download_ytdlp_media,
    infer_cookie_domain_for_url,
    normalize_video_codec,
    resolve_fetch_auth,
)
from open_vivid_dub.schemas import (
    FetchAuthState,
    FetchResult,
    RemoteAudioStream,
    RemoteVideoStream,
    VideoPartInfo,
    VideoSniffResult,
)

_HOST_PLATFORM_MAP: tuple[tuple[str, str], ...] = (
    ("youtube.com", "youtube"),
    ("youtu.be", "youtube"),
    ("youtube-nocookie.com", "youtube"),
    ("vimeo.com", "vimeo"),
    ("twitter.com", "twitter"),
    ("x.com", "twitter"),
    ("tiktok.com", "tiktok"),
    ("ted.com", "ted"),
)


def _infer_platform(url: str, info: dict[str, Any] | None = None) -> str:
    host = (urlparse(url).hostname or "").lower()
    for dom, plat in _HOST_PLATFORM_MAP:
        if host == dom or host.endswith(f".{dom}"):
            return plat
    if info:
        ext_key = str(info.get("extractor_key") or info.get("extractor") or "").strip().lower()
        for key, plat in (
            ("youtube", "youtube"),
            ("vimeo", "vimeo"),
            ("twitter", "twitter"),
            ("tiktok", "tiktok"),
            ("ted", "ted"),
        ):
            if key in ext_key:
                return plat
        if ext_key and ext_key != "generic":
            return ext_key
    return "generic"


def _cookie_domains_for_url(url: str) -> tuple[str, ...]:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return ()
    if any(host == d or host.endswith(f".{d}") for d in ("youtube.com", "youtu.be")):
        return (".youtube.com", "youtube.com", ".google.com")
    root = infer_cookie_domain_for_url(url)
    return (root, root.lstrip(".")) if root.startswith(".") else (root,)


def _quality_id_from_height(height: int, fps: float = 30.0) -> int:
    if height >= 4320:
        return 127
    if height >= 2160:
        return 120
    if height >= 1440:
        return 118
    if height >= 1080:
        return 116 if fps >= 50.0 else 80
    if height >= 720:
        return 74 if fps >= 50.0 else 64
    if height >= 480:
        return 32
    if height >= 360:
        return 16
    return max(1, height)


class YtDlpFetcher(BaseVideoFetcher):
    """Fallback URL fetcher backed by `yt-dlp` (YouTube, Vimeo, TED, generic HTTP URLs)."""

    name = "yt_dlp"
    platform = "generic"

    def supports(self, source: str) -> bool:
        parsed = urlparse(source.strip())
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def sniff(
        self,
        source: str,
        *,
        part: int | None = None,
        cookies_file: Path | None = None,
        cookie_string: str | None = None,
        cookies_from_browser: str | None = "auto",
        strict_auth: bool = False,
        proxy: str | None = None,
        output_dir: Path | None = None,
    ) -> VideoSniffResult:
        try:
            import yt_dlp  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("yt-dlp is not installed. Run `uv sync` first.") from exc

        t0 = time.perf_counter()
        url = source.strip()
        domains = _cookie_domains_for_url(url)
        auth = resolve_fetch_auth(
            cookie_domains=domains,
            cookies_file=cookies_file,
            cookie_string=cookie_string,
            cookies_from_browser=cookies_from_browser,
            strict_auth=strict_auth,
        )

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
        }
        temp_cookie_file = apply_ytdlp_auth_and_proxy(
            ydl_opts,
            url=url,
            auth=auth,
            cookie_domain=domains[0] if domains else None,
            proxy=proxy,
        )
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                raw_info = ydl.extract_info(url, download=False)
        finally:
            if temp_cookie_file is not None and temp_cookie_file.exists():
                temp_cookie_file.unlink()

        if not isinstance(raw_info, dict):
            raise RuntimeError(f"yt-dlp returned no metadata for {url}")

        parts: list[VideoPartInfo] = []
        active_info = raw_info
        part_num = part or 1
        entries = raw_info.get("entries")
        if isinstance(entries, list) and entries:
            valid_entries = [e for e in entries if isinstance(e, dict)]
            for idx, ent in enumerate(valid_entries, start=1):
                parts.append(
                    VideoPartInfo(
                        part_number=idx,
                        part_id=str(ent.get("id") or idx),
                        title=str(ent.get("title") or f"Part {idx}"),
                        duration_sec=float(ent.get("duration") or 0.0),
                        width=int(ent["width"]) if ent.get("width") else None,
                        height=int(ent["height"]) if ent.get("height") else None,
                    )
                )
            if valid_entries:
                clamped_idx = max(0, min(len(valid_entries) - 1, part_num - 1))
                part_num = clamped_idx + 1
                active_info = valid_entries[clamped_idx]

        # Deduplicate video formats by (quality_id, codec), keeping highest bitrate
        best_video_by_key: dict[tuple[int, str], RemoteVideoStream] = {}
        audio_streams: list[RemoteAudioStream] = []
        seen_audio_ids: set[str] = set()

        for fmt in active_info.get("formats") or []:
            if not isinstance(fmt, dict):
                continue
            vcodec_raw = str(fmt.get("vcodec") or "none")
            acodec_raw = str(fmt.get("acodec") or "none")
            fmt_url = str(fmt.get("url") or "")

            if vcodec_raw.lower() != "none" and (fmt.get("height") or fmt.get("width")):
                h = int(fmt.get("height") or 0)
                w = int(fmt.get("width") or 0)
                fps = float(fmt.get("fps") or 0.0)
                if h <= 0:
                    continue
                qid = _quality_id_from_height(h, fps=fps)
                q_label = STANDARD_QUALITY_LABELS.get(qid, f"{h}P")
                norm_codec = normalize_video_codec(vcodec_raw)
                bw = int(round(float(fmt.get("tbr") or fmt.get("vbr") or 0.0) * 1000.0))
                stream = RemoteVideoStream(
                    quality_id=qid,
                    quality_label=q_label,
                    width=w,
                    height=h,
                    fps=fps,
                    codec=norm_codec,
                    codecs_raw=vcodec_raw,
                    bandwidth_bps=max(0, bw),
                    container=str(fmt.get("ext") or "mp4"),
                    urls=[fmt_url] if fmt_url else [],
                )
                key = (qid, norm_codec)
                prev = best_video_by_key.get(key)
                if prev is None or stream.bandwidth_bps > prev.bandwidth_bps:
                    best_video_by_key[key] = stream
            elif acodec_raw.lower() != "none":
                aid = str(fmt.get("format_id") or f"audio_{len(audio_streams)}")
                if aid in seen_audio_ids:
                    continue
                seen_audio_ids.add(aid)
                abr = float(fmt.get("abr") or fmt.get("tbr") or 0.0)
                bw = int(round(abr * 1000.0))
                label = str(fmt.get("format_note") or (f"{int(round(abr))}K" if abr > 0 else aid))
                audio_streams.append(
                    RemoteAudioStream(
                        audio_id=aid,
                        quality_label=label,
                        codec=acodec_raw.split(".", 1)[0].lower(),
                        codecs_raw=acodec_raw,
                        bandwidth_bps=max(0, bw),
                        urls=[fmt_url] if fmt_url else [],
                    )
                )

        video_streams = sorted(
            best_video_by_key.values(),
            key=lambda s: (s.quality_id, s.bandwidth_bps),
            reverse=True,
        )
        audio_streams.sort(key=lambda s: s.bandwidth_bps, reverse=True)

        unlocked_qns: list[int] = []
        accept_descs: list[str] = []
        seen_qns: set[int] = set()
        for vs in video_streams:
            if vs.quality_id not in seen_qns:
                seen_qns.add(vs.quality_id)
                unlocked_qns.append(vs.quality_id)
                accept_descs.append(vs.quality_label)

        has_creds = bool(auth.cookies or auth.cookie_file_for_ytdlp)
        auth_state: FetchAuthState = "logged_in" if has_creds else "guest"
        plat = _infer_platform(url, active_info)
        res = VideoSniffResult(
            platform=plat,
            provider=self.name,
            source_input=source,
            resolved_url=str(active_info.get("webpage_url") or url),
            video_id=str(active_info.get("id") or ""),
            part_id=str(active_info.get("id") or ""),
            part_number=part_num,
            part_title=str(active_info.get("title") or ""),
            title=str(active_info.get("title") or active_info.get("id") or "remote_video"),
            description=str(active_info.get("description") or ""),
            uploader=str(active_info.get("uploader") or active_info.get("channel") or ""),
            uploader_id=str(active_info.get("uploader_id") or active_info.get("channel_id") or "")
            or None,
            duration_sec=float(active_info.get("duration") or 0.0),
            cover_url=active_info.get("thumbnail"),
            auth_state=auth_state,
            auth_source=auth.source,
            auth_warning=auth.warning,
            parts=parts,
            accept_qualities=unlocked_qns,
            accept_descriptions=accept_descs,
            returned_qualities=unlocked_qns,
            video_streams=video_streams,
            audio_streams=audio_streams,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )
        if output_dir is not None:
            out_dir = output_dir.resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "sniff_result.json").write_text(
                res.model_dump_json(indent=2), encoding="utf-8"
            )
        return res

    def download(
        self,
        source: str,
        output_dir: Path,
        *,
        quality: str | int = "best",
        codec: Literal["auto", "avc", "hevc", "av1"] = "auto",
        part: int | None = None,
        audio_only: bool = False,
        download_cover: bool = False,
        download_subtitles: bool = False,
        filename_stem: str | None = None,
        cookies_file: Path | None = None,
        cookie_string: str | None = None,
        cookies_from_browser: str | None = "auto",
        strict_auth: bool = False,
        backend: Literal["auto", "native", "yt_dlp"] = "auto",
        proxy: str | None = None,
    ) -> FetchResult:
        del part, backend
        t0 = time.perf_counter()
        url = source.strip()
        domains = _cookie_domains_for_url(url)
        auth = resolve_fetch_auth(
            cookie_domains=domains,
            cookies_file=cookies_file,
            cookie_string=cookie_string,
            cookies_from_browser=cookies_from_browser,
            strict_auth=strict_auth,
        )
        return download_ytdlp_media(
            url,
            output_dir,
            platform=_infer_platform(url),
            provider=self.name,
            auth=auth,
            cookie_domain=domains[0] if domains else None,
            quality=quality,
            codec=codec,
            audio_only=audio_only,
            download_cover=download_cover,
            download_subtitles=download_subtitles,
            filename_stem=filename_stem,
            proxy=proxy,
            t0=t0,
        )
