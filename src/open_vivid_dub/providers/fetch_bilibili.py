"""Bilibili video sniffer & downloader provider (`BaseVideoFetcher` implementation)."""

from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from open_vivid_dub.providers.base import BaseVideoFetcher
from open_vivid_dub.providers.fetch_common import (
    DEFAULT_FETCH_USER_AGENT,
    STANDARD_QUALITY_ALIASES,
    STANDARD_QUALITY_LABELS,
    ResolvedAuth,
    build_http_client,
    compute_quality_degradation,
    download_with_failover,
    download_ytdlp_media,
    mux_av_streams,
    normalize_video_codec,
    parse_fps,
    parse_quality_target,
    resolve_fetch_auth,
    safe_probe_media,
    sanitize_filename,
    select_audio_stream,
    select_video_stream,
    srt_from_cues,
)
from open_vivid_dub.schemas import (
    FetchAuthState,
    FetchResult,
    RemoteAudioStream,
    RemoteVideoStream,
    VideoPartInfo,
    VideoSniffResult,
)

BILIBILI_REFERER = "https://www.bilibili.com/"
BILIBILI_COOKIE_DOMAINS = (".bilibili.com", "bilibili.com")

_MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]

BILIBILI_QUALITY_LABELS: dict[int, str] = {
    **STANDARD_QUALITY_LABELS,
    127: "8K 超高清",
    126: "杜比视界",
    125: "HDR 真彩",
    120: "4K 超清",
    116: "1080P60 高帧率",
    112: "1080P+ 高码率",
    80: "1080P 高清",
    74: "720P60 高帧率",
    64: "720P 高清",
    32: "480P 清晰",
    16: "360P 流畅",
}

BILIBILI_QUALITY_ALIASES: dict[str, int] = {
    **STANDARD_QUALITY_ALIASES,
    **{label.strip().lower(): qid for qid, label in BILIBILI_QUALITY_LABELS.items()},
    # Bilibili support_formats `new_description` variants
    "1080p 高码率": 112,
    "1080p 60帧": 116,
    "高清 1080p": 80,
    "高清 720p": 64,
    "清晰 480p": 32,
    "流畅 360p": 16,
    "超清 4k": 120,
    "超高清 8k": 127,
}

BILIBILI_AUDIO_LABELS: dict[int, str] = {
    30251: "Hi-Res FLAC",
    30250: "Dolby Atmos",
    30280: "192K AAC",
    30232: "132K AAC",
    30216: "64K AAC",
}

_BV_RE = re.compile(r"\b(BV[0-9A-Za-z]{10})\b", re.IGNORECASE)
_AV_RE = re.compile(r"\bav(\d+)\b", re.IGNORECASE)
_BANGUMI_RE = re.compile(r"bilibili\.com/bangumi/play/(ep\d+|ss\d+)", re.IGNORECASE)
_CHEESE_RE = re.compile(r"bilibili\.com/cheese/play/(ep\d+|ss\d+)", re.IGNORECASE)
_SHORT_HOSTS = {"b23.tv", "bili2233.cn", "acg.tv"}


@dataclass(frozen=True)
class BilibiliTarget:
    """Parsed Bilibili URL or bare video ID target."""

    source_input: str
    resolved_url: str
    bvid: str | None = None
    aid: int | None = None
    part_number: int = 1
    is_bangumi: bool = False


def is_bilibili_source(source: str) -> bool:
    """Return True if `source` looks like a Bilibili URL, shortlink, or BV/av ID."""
    stripped = source.strip()
    if _BV_RE.fullmatch(stripped) or _AV_RE.fullmatch(stripped):
        return True
    parsed = urllib.parse.urlparse(stripped)
    host = parsed.netloc.lower().split(":")[0]
    if not host:
        return False
    return (
        host == "bilibili.com"
        or host.endswith(".bilibili.com")
        or host in _SHORT_HOSTS
        or any(host.endswith(f".{d}") for d in _SHORT_HOSTS)
    )


def _normalize_bvid(raw_bvid: str) -> str:
    return "BV" + raw_bvid[2:]


def parse_bilibili_target(
    source: str,
    *,
    part: int | None = None,
    client: httpx.Client | None = None,
) -> BilibiliTarget:
    """Parse a BV/av ID, full URL, or `b23.tv` short link into a `BilibiliTarget`."""
    raw = source.strip()
    if not raw:
        raise ValueError("Bilibili source cannot be empty.")

    if _BV_RE.fullmatch(raw):
        bvid = _normalize_bvid(raw)
        p_num = part if part is not None and part >= 1 else 1
        return BilibiliTarget(
            source_input=source,
            resolved_url=f"https://www.bilibili.com/video/{bvid}/",
            bvid=bvid,
            part_number=p_num,
        )

    if _AV_RE.fullmatch(raw):
        aid = int(raw[2:])
        p_num = part if part is not None and part >= 1 else 1
        return BilibiliTarget(
            source_input=source,
            resolved_url=f"https://www.bilibili.com/video/av{aid}/",
            aid=aid,
            part_number=p_num,
        )

    resolved_url = raw
    parsed = urllib.parse.urlparse(raw)
    host = parsed.netloc.lower().split(":")[0]
    if host in _SHORT_HOSTS or any(host.endswith(f".{d}") for d in _SHORT_HOSTS):
        if client is not None:
            resp = client.get(raw, follow_redirects=True)
            resolved_url = str(resp.url)
        else:
            with httpx.Client(
                headers={"User-Agent": DEFAULT_FETCH_USER_AGENT},
                follow_redirects=True,
                timeout=15.0,
            ) as tmp_client:
                resp = tmp_client.get(raw)
                resolved_url = str(resp.url)
        parsed = urllib.parse.urlparse(resolved_url)

    query = urllib.parse.parse_qs(parsed.query)
    url_part = 1
    if "p" in query and query["p"]:
        try:
            url_part = max(1, int(query["p"][-1]))
        except ValueError:
            url_part = 1
    p_num = part if part is not None and part >= 1 else url_part

    if _BANGUMI_RE.search(resolved_url) or _CHEESE_RE.search(resolved_url):
        return BilibiliTarget(
            source_input=source,
            resolved_url=resolved_url,
            part_number=p_num,
            is_bangumi=True,
        )

    bvid_match = _BV_RE.search(parsed.path) or (
        _BV_RE.search(query["bvid"][0]) if query.get("bvid") else None
    )
    if bvid_match:
        return BilibiliTarget(
            source_input=source,
            resolved_url=resolved_url,
            bvid=_normalize_bvid(bvid_match.group(1)),
            part_number=p_num,
        )

    aid_match = _AV_RE.search(parsed.path) or (
        _AV_RE.search(query["aid"][0]) if query.get("aid") else None
    )
    if aid_match:
        return BilibiliTarget(
            source_input=source,
            resolved_url=resolved_url,
            aid=int(aid_match.group(1)),
            part_number=p_num,
        )

    raise ValueError(f"Unsupported or unrecognized Bilibili URL/ID: {source}")


def compute_wbi_mixin_key(img_url: str, sub_url: str) -> str:
    """Derive the 32-char WBI mixin key from Bilibili `/nav` `img_url` and `sub_url`."""
    img_key = img_url.rsplit("/", 1)[-1].split(".")[0]
    sub_key = sub_url.rsplit("/", 1)[-1].split(".")[0]
    raw_key = img_key + sub_key
    if len(raw_key) < 64:
        raise RuntimeError("Invalid WBI key material returned by Bilibili /nav endpoint.")
    return "".join(raw_key[i] for i in _MIXIN_KEY_ENC_TAB)[:32]


def sign_wbi_params(
    params: dict[str, Any],
    mixin_key: str,
    *,
    wts: int | None = None,
) -> dict[str, str | int]:
    """Attach `wts` and MD5 `w_rid` signature to Bilibili WBI query parameters."""
    signed: dict[str, Any] = {**params, "wts": int(time.time()) if wts is None else wts}
    filtered = {
        str(k): "".join(ch for ch in str(v) if ch not in "!'()*")
        for k, v in sorted(signed.items())
    }
    query = urllib.parse.urlencode(filtered)
    w_rid = hashlib.md5(f"{query}{mixin_key}".encode()).hexdigest()
    return {**filtered, "w_rid": w_rid}


def rank_cdn_urls(stream: dict[str, Any]) -> list[str]:
    """Deduplicate stream URLs and prefer fast `upos` mirrors over throttled `mcdn` nodes."""
    candidates = [
        stream.get("baseUrl"),
        stream.get("base_url"),
        *(stream.get("backupUrl") or []),
        *(stream.get("backup_url") or []),
    ]
    seen: set[str] = set()
    uniq: list[str] = []
    for url in candidates:
        if isinstance(url, str) and url and url not in seen:
            seen.add(url)
            uniq.append(url)

    def _priority(url: str) -> tuple[int, str]:
        host = urllib.parse.urlparse(url).netloc.lower()
        if "mcdn" in host or "szbdyd" in host or ":8082" in host:
            return (2, host)
        if "upos-" in host:
            return (0, host)
        return (1, host)

    return sorted(uniq, key=_priority)


class BilibiliFetcher(BaseVideoFetcher):
    """Native Bilibili WBI API sniffer/downloader with `yt-dlp` Bangumi fallback."""

    name = "bilibili"
    platform = "bilibili"
    cookie_domains = BILIBILI_COOKIE_DOMAINS
    session_cookie_keys = ("SESSDATA",)

    def supports(self, source: str) -> bool:
        return is_bilibili_source(source)

    def _open_client(
        self,
        cookies: dict[str, str],
        *,
        proxy: str | None = None,
        timeout: float = 20.0,
    ) -> httpx.Client:
        return build_http_client(
            cookies,
            cookie_domains=self.cookie_domains,
            headers={"Referer": BILIBILI_REFERER, "Origin": "https://www.bilibili.com"},
            proxy=proxy,
            timeout=timeout,
        )

    @staticmethod
    def _ensure_guest_buvid(client: httpx.Client) -> None:
        # Inspect the underlying jar directly so multi-domain cookies never raise CookieConflict.
        if any(c.name == "buvid3" and c.value for c in client.cookies.jar):
            return
        resp = client.get("https://api.bilibili.com/x/frontend/finger/spi")
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") == 0 and isinstance(payload.get("data"), dict):
            b3 = payload["data"].get("b_3")
            b4 = payload["data"].get("b_4")
            if b3:
                client.cookies.set("buvid3", str(b3), domain=".bilibili.com")
            if b4:
                client.cookies.set("buvid4", str(b4), domain=".bilibili.com")

    @staticmethod
    def _fetch_nav_info(client: httpx.Client) -> tuple[FetchAuthState, str]:
        resp = client.get("https://api.bilibili.com/x/web-interface/nav")
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data")
        if not isinstance(data, dict) or "wbi_img" not in data:
            raise RuntimeError(f"Unexpected Bilibili /nav response: code={payload.get('code')}")

        is_login = bool(data.get("isLogin"))
        vip_status = int(data.get("vipStatus") or 0)
        if is_login and vip_status == 1:
            auth_state: FetchAuthState = "vip"
        elif is_login:
            auth_state = "logged_in"
        else:
            auth_state = "guest"

        wbi_img = data["wbi_img"]
        mixin_key = compute_wbi_mixin_key(str(wbi_img["img_url"]), str(wbi_img["sub_url"]))
        return auth_state, mixin_key

    @staticmethod
    def _download_optional_subtitles(
        client: httpx.Client,
        *,
        bvid: str,
        cid: int,
        mixin_key: str,
        out_dir: Path,
        stem: str,
    ) -> list[str]:
        params = sign_wbi_params({"bvid": bvid, "cid": cid}, mixin_key)
        resp = client.get("https://api.bilibili.com/x/player/wbi/v2", params=params)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") != 0:
            return []
        sub_list = (payload.get("data") or {}).get("subtitle", {}).get("subtitles") or []
        saved: list[str] = []
        for sub in sub_list:
            sub_url = str(sub.get("subtitle_url") or "")
            if not sub_url:
                continue
            if sub_url.startswith("//"):
                sub_url = f"https:{sub_url}"
            lan = sanitize_filename(str(sub.get("lan") or "sub"), max_len=24)
            sub_resp = client.get(sub_url)
            sub_resp.raise_for_status()
            body = sub_resp.json().get("body") or []
            cues = [
                (
                    float(item.get("from") or 0.0),
                    float(item.get("to") or float(item.get("from") or 0.0) + 0.5),
                    str(item.get("content") or ""),
                )
                for item in body
            ]
            srt_text = srt_from_cues(cues)
            if not srt_text:
                continue
            srt_path = out_dir / f"{stem}.{lan}.srt"
            srt_path.write_text(srt_text, encoding="utf-8")
            saved.append(str(srt_path))
        return saved

    def _sniff_with_auth(
        self,
        source: str,
        *,
        auth: ResolvedAuth,
        part: int | None = None,
        proxy: str | None = None,
        output_dir: Path | None = None,
    ) -> tuple[VideoSniffResult, str]:
        t0 = time.perf_counter()
        with self._open_client(auth.cookies, proxy=proxy) as client:
            self._ensure_guest_buvid(client)
            target = parse_bilibili_target(source, part=part, client=client)
            auth_state, mixin_key = self._fetch_nav_info(client)

            if target.is_bangumi:
                res = VideoSniffResult(
                    platform=self.platform,
                    provider=self.name,
                    source_input=source,
                    resolved_url=target.resolved_url,
                    video_id="",
                    part_id="",
                    part_number=target.part_number,
                    title=target.resolved_url,
                    requires_fallback_backend=True,
                    redirect_url=target.resolved_url,
                    auth_state=auth_state,
                    auth_source=auth.source,
                    auth_warning=auth.warning,
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                )
                self._maybe_write_sniff(res, output_dir)
                return res, mixin_key

            view_params = {"bvid": target.bvid} if target.bvid else {"aid": str(target.aid)}
            view_resp = client.get(
                "https://api.bilibili.com/x/web-interface/view", params=view_params
            )
            view_resp.raise_for_status()
            view_payload = view_resp.json()
            if view_payload.get("code") != 0:
                code = view_payload.get("code")
                msg = view_payload.get("message")
                raise RuntimeError(f"Bilibili /view failed (code={code}): {msg}")

            vdata = view_payload["data"]
            bvid = str(vdata["bvid"])
            aid = str(vdata["aid"]) if vdata.get("aid") is not None else (
                str(target.aid) if target.aid is not None else None
            )
            title = str(vdata.get("title") or bvid)
            redirect_url = vdata.get("redirect_url")
            if isinstance(redirect_url, str) and "/bangumi/" in redirect_url:
                res = VideoSniffResult(
                    platform=self.platform,
                    provider=self.name,
                    source_input=source,
                    resolved_url=target.resolved_url,
                    video_id=bvid,
                    secondary_id=aid,
                    part_id=str(vdata.get("cid") or ""),
                    part_number=target.part_number,
                    title=title,
                    requires_fallback_backend=True,
                    redirect_url=redirect_url,
                    auth_state=auth_state,
                    auth_source=auth.source,
                    auth_warning=auth.warning,
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                )
                self._maybe_write_sniff(res, output_dir)
                return res, mixin_key

            raw_pages = vdata.get("pages") or []
            parts = [
                VideoPartInfo(
                    part_number=int(pg.get("page") or idx),
                    part_id=str(pg["cid"]),
                    title=str(pg.get("part") or f"P{idx}"),
                    duration_sec=float(pg.get("duration") or 0.0),
                    width=(pg.get("dimension") or {}).get("width"),
                    height=(pg.get("dimension") or {}).get("height"),
                )
                for idx, pg in enumerate(raw_pages, start=1)
            ]

            if parts:
                if target.part_number > len(parts):
                    raise ValueError(
                        f"Requested part p={target.part_number} exceeds available parts "
                        f"({len(parts)})."
                    )
                chosen_part = parts[target.part_number - 1]
                cid = int(chosen_part.part_id)
                part_title = chosen_part.title
                duration_sec = chosen_part.duration_sec or float(vdata.get("duration") or 0.0)
            else:
                cid = int(vdata["cid"])
                part_title = title
                duration_sec = float(vdata.get("duration") or 0.0)

            play_params = sign_wbi_params(
                {"bvid": bvid, "cid": cid, "qn": 127, "fnval": 4048, "fnver": 0, "fourk": 1},
                mixin_key,
            )
            play_resp = client.get(
                "https://api.bilibili.com/x/player/wbi/playurl", params=play_params
            )
            play_resp.raise_for_status()
            play_payload = play_resp.json()
            if play_payload.get("code") != 0:
                code = play_payload.get("code")
                msg = play_payload.get("message")
                raise RuntimeError(f"Bilibili playurl failed (code={code}): {msg}")
            pdata = play_payload["data"]

            accept_qns = [int(q) for q in (pdata.get("accept_quality") or [])]
            accept_descs = [str(d) for d in (pdata.get("accept_description") or [])]
            label_map = {**BILIBILI_QUALITY_LABELS}
            for sf in pdata.get("support_formats") or []:
                if sf.get("quality") is not None:
                    qid_sf = int(sf["quality"])
                    label_map[qid_sf] = str(
                        sf.get("new_description")
                        or sf.get("display_desc")
                        or label_map.get(qid_sf, "")
                    )

            dash = pdata.get("dash") or {}
            video_streams: list[RemoteVideoStream] = []
            for vs in dash.get("video") or []:
                qid = int(vs["id"])
                codecs_raw = str(vs.get("codecs") or "")
                video_streams.append(
                    RemoteVideoStream(
                        quality_id=qid,
                        quality_label=label_map.get(qid, f"qn={qid}"),
                        width=int(vs.get("width") or 0),
                        height=int(vs.get("height") or 0),
                        fps=parse_fps(vs.get("frameRate") or vs.get("frame_rate")),
                        codec_id=int(vs["codecid"]) if vs.get("codecid") is not None else None,
                        codec=normalize_video_codec(codecs_raw),
                        codecs_raw=codecs_raw,
                        bandwidth_bps=int(vs.get("bandwidth") or 0),
                        urls=rank_cdn_urls(vs),
                    )
                )

            raw_audios: list[dict[str, Any]] = list(dash.get("audio") or [])
            dolby_audios = (dash.get("dolby") or {}).get("audio") or []
            if isinstance(dolby_audios, list):
                raw_audios.extend(dolby_audios)
            flac_audio = (dash.get("flac") or {}).get("audio")
            if isinstance(flac_audio, dict):
                raw_audios.append(flac_audio)

            audio_streams: list[RemoteAudioStream] = []
            for aud in raw_audios:
                aid_val = int(aud.get("id") or 0)
                codecs_raw = str(aud.get("codecs") or "")
                audio_streams.append(
                    RemoteAudioStream(
                        audio_id=str(aid_val),
                        quality_label=BILIBILI_AUDIO_LABELS.get(aid_val, f"audio={aid_val}"),
                        codec="flac" if aid_val == 30251 else "aac",
                        codecs_raw=codecs_raw,
                        bandwidth_bps=int(aud.get("bandwidth") or 0),
                        urls=rank_cdn_urls(aud),
                    )
                )

            durl_items = pdata.get("durl") or []
            progressive_urls = [str(item["url"]) for item in durl_items if item.get("url")]

            owner = vdata.get("owner") or {}
            returned_qns = sorted({s.quality_id for s in video_streams}, reverse=True)
            if not returned_qns and pdata.get("quality") is not None:
                returned_qns = [int(pdata["quality"])]

            res = VideoSniffResult(
                platform=self.platform,
                provider=self.name,
                source_input=source,
                resolved_url=target.resolved_url,
                video_id=bvid,
                secondary_id=aid,
                part_id=str(cid),
                part_number=target.part_number,
                part_title=part_title,
                title=title,
                description=str(vdata.get("desc") or ""),
                uploader=str(owner.get("name") or ""),
                uploader_id=str(owner["mid"]) if owner.get("mid") is not None else None,
                duration_sec=duration_sec,
                cover_url=str(vdata["pic"]) if vdata.get("pic") else None,
                auth_state=auth_state,
                auth_source=auth.source,
                auth_warning=auth.warning,
                parts=parts,
                accept_qualities=accept_qns,
                accept_descriptions=accept_descs,
                returned_qualities=returned_qns,
                video_streams=video_streams,
                audio_streams=audio_streams,
                progressive_urls=progressive_urls,
                extra={"bvid": bvid, "aid": aid, "cid": cid},
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )
            self._maybe_write_sniff(res, output_dir)
            return res, mixin_key

    @staticmethod
    def _quality_aliases_for(sniff_res: VideoSniffResult | None = None) -> dict[str, int]:
        """Build quality label -> ID mapping from static aliases and live sniff metadata."""
        aliases = dict(BILIBILI_QUALITY_ALIASES)
        if sniff_res is not None:
            for qid, desc in zip(
                sniff_res.accept_qualities, sniff_res.accept_descriptions, strict=False
            ):
                if desc.strip():
                    aliases[desc.strip().lower()] = qid
            for stream in sniff_res.video_streams:
                if stream.quality_label.strip():
                    aliases[stream.quality_label.strip().lower()] = stream.quality_id
        return aliases

    @staticmethod
    def _maybe_write_sniff(res: VideoSniffResult, output_dir: Path | None) -> None:
        if output_dir is not None:
            out = output_dir.resolve()
            out.mkdir(parents=True, exist_ok=True)
            (out / "sniff_result.json").write_text(
                res.model_dump_json(indent=2), encoding="utf-8"
            )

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
        auth = resolve_fetch_auth(
            cookie_domains=self.cookie_domains,
            session_cookie_keys=self.session_cookie_keys,
            cookies_file=cookies_file,
            cookie_string=cookie_string,
            cookies_from_browser=cookies_from_browser,
            strict_auth=strict_auth,
        )
        res, _ = self._sniff_with_auth(
            source,
            auth=auth,
            part=part,
            proxy=proxy,
            output_dir=output_dir,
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
        t0 = time.perf_counter()
        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        auth = resolve_fetch_auth(
            cookie_domains=self.cookie_domains,
            session_cookie_keys=self.session_cookie_keys,
            cookies_file=cookies_file,
            cookie_string=cookie_string,
            cookies_from_browser=cookies_from_browser,
            strict_auth=strict_auth,
        )

        if backend == "yt_dlp":
            return download_ytdlp_media(
                source,
                out_dir,
                platform=self.platform,
                provider=f"{self.name}+yt_dlp",
                auth=auth,
                cookie_domain=".bilibili.com",
                quality=quality,
                quality_aliases=self._quality_aliases_for(),
                audio_only=audio_only,
                download_cover=download_cover,
                download_subtitles=download_subtitles,
                filename_stem=filename_stem,
                proxy=proxy,
                t0=t0,
            )

        sniff_res, mixin_key = self._sniff_with_auth(
            source,
            auth=auth,
            part=part,
            proxy=proxy,
            output_dir=out_dir,
        )

        quality_aliases = self._quality_aliases_for(sniff_res)
        if sniff_res.requires_fallback_backend:
            if backend == "native":
                raise RuntimeError(
                    "Target is a Bilibili Bangumi/Course URL; use backend='auto' or 'yt_dlp'."
                )
            return download_ytdlp_media(
                sniff_res.redirect_url or sniff_res.resolved_url,
                out_dir,
                platform=self.platform,
                provider=f"{self.name}+yt_dlp",
                auth=auth,
                cookie_domain=".bilibili.com",
                quality=quality,
                quality_aliases=quality_aliases,
                audio_only=audio_only,
                download_cover=download_cover,
                download_subtitles=download_subtitles,
                filename_stem=filename_stem,
                proxy=proxy,
                sniff_res=sniff_res,
                t0=t0,
            )

        requested_qn = parse_quality_target(quality, quality_aliases)
        if filename_stem:
            stem = sanitize_filename(filename_stem, default="bilibili_video", max_len=100)
        else:
            part_suffix = f"_P{sniff_res.part_number:02d}" if len(sniff_res.parts) > 1 else ""
            safe_title = sanitize_filename(sniff_res.title, default="bilibili_video")
            stem = f"{safe_title}{part_suffix}_{sniff_res.video_id}"

        selected_video: RemoteVideoStream | None = None
        selected_audio = select_audio_stream(sniff_res.audio_streams)
        selected_qn: int | None = None
        selected_label = ""
        degraded = False
        degrade_reason: str | None = None
        cover_path: Path | None = None
        subtitle_paths: list[str] = []

        with self._open_client(auth.cookies, proxy=proxy, timeout=60.0) as client:
            self._ensure_guest_buvid(client)

            if audio_only:
                if selected_audio is None:
                    raise RuntimeError("No audio stream available for audio-only download.")
                raw_audio = out_dir / f"{stem}.a{selected_audio.audio_id}.audio.m4s.tmp"
                final_path = out_dir / f"{stem}.m4a"
                try:
                    download_with_failover(
                        client,
                        selected_audio.urls,
                        raw_audio,
                        headers={"Referer": BILIBILI_REFERER},
                    )
                    mux_av_streams(raw_audio, None, final_path)
                finally:
                    raw_audio.unlink(missing_ok=True)
                selected_label = selected_audio.quality_label
            elif sniff_res.video_streams:
                selected_video = select_video_stream(
                    sniff_res.video_streams,
                    requested_qn=requested_qn,
                    codec=codec,
                )
                selected_qn = selected_video.quality_id
                selected_label = selected_video.quality_label
                degraded, degrade_reason = compute_quality_degradation(
                    requested_quality=quality,
                    requested_qn=requested_qn,
                    selected_qn=selected_qn,
                    accept_qualities=sniff_res.accept_qualities,
                    auth_state=sniff_res.auth_state,
                    quality_labels=BILIBILI_QUALITY_LABELS,
                )
                raw_video = (
                    out_dir / f"{stem}.q{selected_qn}.{selected_video.codec}.video.m4s.tmp"
                )
                audio_tag = selected_audio.audio_id if selected_audio else "0"
                raw_audio = out_dir / f"{stem}.a{audio_tag}.audio.m4s.tmp"
                final_path = out_dir / f"{stem}.mp4"
                try:
                    download_with_failover(
                        client,
                        selected_video.urls,
                        raw_video,
                        headers={"Referer": BILIBILI_REFERER},
                    )
                    audio_in: Path | None = None
                    if selected_audio is not None and selected_audio.urls:
                        download_with_failover(
                            client,
                            selected_audio.urls,
                            raw_audio,
                            headers={"Referer": BILIBILI_REFERER},
                        )
                        audio_in = raw_audio
                    mux_av_streams(raw_video, audio_in, final_path)
                finally:
                    raw_video.unlink(missing_ok=True)
                    raw_audio.unlink(missing_ok=True)
            elif sniff_res.progressive_urls:
                final_path = out_dir / f"{stem}.mp4"
                download_with_failover(
                    client,
                    sniff_res.progressive_urls,
                    final_path,
                    headers={"Referer": BILIBILI_REFERER},
                )
                selected_qn = (
                    sniff_res.returned_qualities[0] if sniff_res.returned_qualities else None
                )
                selected_label = BILIBILI_QUALITY_LABELS.get(selected_qn or 0, "progressive")
            else:
                raise RuntimeError("Bilibili playurl returned neither DASH streams nor durl.")

            if download_cover and sniff_res.cover_url:
                ext = Path(urllib.parse.urlparse(sniff_res.cover_url).path).suffix or ".jpg"
                cover_path = out_dir / f"{stem}_cover{ext}"
                download_with_failover(
                    client,
                    [sniff_res.cover_url],
                    cover_path,
                    headers={"Referer": BILIBILI_REFERER},
                )

            if download_subtitles:
                subtitle_paths = self._download_optional_subtitles(
                    client,
                    bvid=sniff_res.video_id,
                    cid=int(sniff_res.part_id),
                    mixin_key=mixin_key,
                    out_dir=out_dir,
                    stem=stem,
                )

        media_info = safe_probe_media(final_path, source_uri=sniff_res.resolved_url)
        elapsed = round(time.perf_counter() - t0, 3)

        result = FetchResult(
            platform=self.platform,
            provider=self.name,
            source_input=source,
            resolved_url=sniff_res.resolved_url,
            video_id=sniff_res.video_id,
            part_id=sniff_res.part_id,
            part_number=sniff_res.part_number,
            title=sniff_res.title,
            auth_state=sniff_res.auth_state,
            auth_source=sniff_res.auth_source,
            auth_warning=sniff_res.auth_warning,
            requested_quality=str(quality),
            selected_quality_id=selected_qn,
            selected_quality_label=selected_label,
            selected_video_codec=selected_video.codecs_raw if selected_video else None,
            selected_audio_codec=selected_audio.codecs_raw if selected_audio else None,
            quality_degraded=degraded,
            degrade_reason=degrade_reason,
            audio_only=audio_only,
            output_path=str(final_path),
            cover_path=str(cover_path) if cover_path else None,
            subtitle_paths=subtitle_paths,
            file_size_bytes=final_path.stat().st_size,
            media_info=media_info,
            sniff_result=sniff_res,
            elapsed_sec=elapsed,
        )
        (out_dir / "fetch_result.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )
        return result
