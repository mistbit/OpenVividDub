"""Unit & mocked end-to-end tests for generalized `fetch` atom and `BilibiliFetcher`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from typer.testing import CliRunner

from open_vivid_dub.atoms import fetch as fetch_mod
from open_vivid_dub.atoms.fetch import download_video, sniff_video, verify_fetch
from open_vivid_dub.atoms.ingest import ingest
from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.cli import app
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.providers import fetch_common
from open_vivid_dub.providers.base import BaseVideoFetcher
from open_vivid_dub.providers.fetch_bilibili import (
    BilibiliFetcher,
    compute_wbi_mixin_key,
    is_bilibili_source,
    parse_bilibili_target,
    rank_cdn_urls,
    sign_wbi_params,
)
from open_vivid_dub.providers.fetchers import FETCHER_REGISTRY, can_fetch_source, resolve_fetcher
from open_vivid_dub.schemas import (
    CheckStatus,
    FetchResult,
    RemoteAudioStream,
    RemoteVideoStream,
    VideoSniffResult,
)


def test_registry_extensibility_and_auto_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "bilibili" in FETCHER_REGISTRY.list_names()
    assert "yt_dlp" in FETCHER_REGISTRY.list_names()
    assert can_fetch_source("BV1GJ411x7h7")
    assert can_fetch_source("https://www.bilibili.com/video/BV1GJ411x7h7")
    assert can_fetch_source("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert not can_fetch_source("not_a_url_or_id")
    assert isinstance(resolve_fetcher("BV1GJ411x7h7"), BilibiliFetcher)
    assert resolve_fetcher("https://www.youtube.com/watch?v=dQw4w9WgXcQ").name == "yt_dlp"

    with pytest.raises(ValueError, match="Currently supported platforms"):
        resolve_fetcher("not_a_url_or_id")

    class _MockSiteFetcher(BaseVideoFetcher):
        name = "mocksite"
        platform = "mocksite"

        def supports(self, source: str) -> bool:
            return "mocksite.example" in source

        def sniff(self, source: str, **kwargs: Any) -> VideoSniffResult:
            return VideoSniffResult(
                platform=self.platform,
                provider=self.name,
                source_input=source,
                resolved_url=source,
                video_id="M123",
                title="Mock Site Clip",
                duration_sec=5.0,
            )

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
            out = output_dir / "mock.mp4"
            out.write_bytes(b"fake")
            return FetchResult(
                platform=self.platform,
                provider=self.name,
                source_input=source,
                resolved_url=source,
                video_id="M123",
                title="Mock Site Clip",
                requested_quality=str(quality),
                output_path=str(out),
                file_size_bytes=4,
            )

    monkeypatch.setitem(FETCHER_REGISTRY._factories, "mocksite", _MockSiteFetcher)
    sniffed = sniff_video("https://mocksite.example/v/123")
    assert sniffed.platform == "mocksite"
    assert sniffed.video_id == "M123"
    dl = download_video("https://mocksite.example/v/123", tmp_path, provider="mocksite")
    assert dl.platform == "mocksite"
    assert Path(dl.output_path).exists()


def test_parse_bilibili_target_variants() -> None:
    assert is_bilibili_source("BV1GJ411x7h7")
    assert is_bilibili_source("bv1GJ411x7h7")
    assert is_bilibili_source("av170001")
    assert is_bilibili_source("https://www.bilibili.com/video/BV1GJ411x7h7/?p=2")
    assert is_bilibili_source("https://b23.tv/abcd123")
    assert not is_bilibili_source("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert not is_bilibili_source("/tmp/local_video.mp4")

    t_bv = parse_bilibili_target("bv1GJ411x7h7")
    assert t_bv.bvid == "BV1GJ411x7h7"
    assert t_bv.part_number == 1

    t_av = parse_bilibili_target("https://www.bilibili.com/video/av170001?p=3")
    assert t_av.aid == 170001
    assert t_av.part_number == 3

    t_override = parse_bilibili_target("https://www.bilibili.com/video/BV1GJ411x7h7?p=3", part=2)
    assert t_override.part_number == 2

    t_fest = parse_bilibili_target("https://www.bilibili.com/festival/bh3?bvid=BV1tr4y1f7p2")
    assert t_fest.bvid == "BV1tr4y1f7p2"

    t_bangumi = parse_bilibili_target("https://www.bilibili.com/bangumi/play/ep123456")
    assert t_bangumi.is_bangumi is True

    def _shortlink_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "b23.tv":
            return httpx.Response(
                302,
                headers={"Location": "https://www.bilibili.com/video/BV1xx411c7mD?p=4"},
            )
        return httpx.Response(200, text="ok")

    with httpx.Client(
        transport=httpx.MockTransport(_shortlink_handler),
        follow_redirects=True,
    ) as cl:
        t_short = parse_bilibili_target("https://b23.tv/xyz999", client=cl)
    assert t_short.bvid == "BV1xx411c7mD"
    assert t_short.part_number == 4

    with pytest.raises(ValueError, match="Unsupported or unrecognized"):
        parse_bilibili_target("https://www.bilibili.com/read/cv12345")


def test_wbi_signing_and_cdn_ranking() -> None:
    img_url = "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png"
    sub_url = "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png"
    mixin = compute_wbi_mixin_key(img_url, sub_url)
    assert mixin == "ea1db124af3c7062474693fa704f4ff8"

    signed = sign_wbi_params({"bvid": "BV1GJ411x7h7", "note": "a!b'c*"}, mixin, wts=1700000000)
    assert signed["note"] == "abc"
    assert signed["wts"] == "1700000000"
    assert len(str(signed["w_rid"])) == 32

    ranked = rank_cdn_urls(
        {
            "baseUrl": "https://xy113x0x1.mcdn.bilivideo.cn:8082/v.m4s",
            "backupUrl": [
                "https://cn-jxjj-ct-01-02.bilivideo.com/v.m4s",
                "https://upos-sz-mirrorcoso1.bilivideo.com/v.m4s",
                "https://upos-sz-mirrorcoso1.bilivideo.com/v.m4s",
            ],
        }
    )
    assert ranked == [
        "https://upos-sz-mirrorcoso1.bilivideo.com/v.m4s",
        "https://cn-jxjj-ct-01-02.bilivideo.com/v.m4s",
        "https://xy113x0x1.mcdn.bilivideo.cn:8082/v.m4s",
    ]
    assert fetch_common.normalize_video_codec("avc1.64001F") == "avc"
    assert fetch_common.normalize_video_codec("hev1.1.6.L120.90") == "hevc"
    assert fetch_common.normalize_video_codec("av01.0.08M.08") == "av1"


def test_shared_auth_resolution_and_browser_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cookies_txt = tmp_path / "cookies.txt"
    cookies_txt.write_text(
        "# Netscape HTTP Cookie File\n"
        ".bilibili.com\tTRUE\t/\tFALSE\t0\tSESSDATA\tsecret_sess\n"
        ".youtube.com\tTRUE\t/\tFALSE\t0\tPREF\tignore_other_domain\n",
        encoding="utf-8",
    )

    auth_file = fetch_common.resolve_fetch_auth(
        cookie_domains=(".bilibili.com", "bilibili.com"),
        session_cookie_keys=("SESSDATA",),
        cookies_file=cookies_txt,
        cookie_string="SESSDATA=from_str",
        cookies_from_browser="chrome",
        strict_auth=False,
    )
    assert auth_file.source == "cookies_file"
    assert auth_file.cookies == {"SESSDATA": "secret_sess"}

    auth_str = fetch_common.resolve_fetch_auth(
        cookie_domains=(".bilibili.com", "bilibili.com"),
        cookies_file=None,
        cookie_string="Cookie: SESSDATA=abc; buvid3=xyz",
        cookies_from_browser="chrome",
        strict_auth=False,
    )
    assert auth_str.source == "cookie_string"
    assert auth_str.cookies == {"SESSDATA": "abc", "buvid3": "xyz"}

    def _raise_perm(_spec: str, *, domains: tuple[str, ...] = ()) -> dict[str, str]:
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(fetch_common, "extract_browser_cookies", _raise_perm)
    auth_fallback = fetch_common.resolve_fetch_auth(
        cookie_domains=(".bilibili.com",),
        cookies_file=None,
        cookie_string=None,
        cookies_from_browser="chrome",
        strict_auth=False,
    )
    assert auth_fallback.source == "guest"
    assert auth_fallback.warning is not None
    assert "PermissionError" in auth_fallback.warning

    with pytest.raises(RuntimeError, match="Could not read chrome cookies"):
        fetch_common.resolve_fetch_auth(
            cookie_domains=(".bilibili.com",),
            cookies_file=None,
            cookie_string=None,
            cookies_from_browser="chrome",
            strict_auth=True,
        )


def test_build_http_client_dedupes_domains_and_avoids_cookie_conflict() -> None:
    cookies = {"SESSDATA": "s_val", "buvid3": "b3_val"}
    with fetch_common.build_http_client(
        cookies,
        cookie_domains=("bilibili.com", ".bilibili.com"),
    ) as client:
        assert len(list(client.cookies.jar)) == 2
        assert client.cookies.get("buvid3") == "b3_val"
        for url in ("https://bilibili.com/", "https://www.bilibili.com/", "https://api.bilibili.com/"):
            hdr = client.build_request("GET", url).headers.get("cookie", "")
            assert hdr.count("buvid3=b3_val") == 1
            assert hdr.count("SESSDATA=s_val") == 1

    # Distinct domains are still preserved, and _ensure_guest_buvid handles multi-domain jars.
    spi_called = False

    def _fail_if_spi(request: httpx.Request) -> httpx.Response:
        nonlocal spi_called
        spi_called = True
        return httpx.Response(500)

    fetcher = BilibiliFetcher()
    with fetcher._open_client(cookies) as bili_client:
        assert len(list(bili_client.cookies.jar)) == 2
        bili_client._transport = httpx.MockTransport(_fail_if_spi)
        bili_client.cookies.set("buvid3", "b3_sub", domain="api.bilibili.com")
        fetcher._ensure_guest_buvid(bili_client)
    assert spi_called is False


def test_parse_quality_target_accepts_bilibili_display_labels() -> None:
    sniff = VideoSniffResult(
        platform="bilibili",
        provider="bilibili",
        source_input="BV1TEST12345",
        resolved_url="https://www.bilibili.com/video/BV1TEST12345/",
        video_id="BV1TEST12345",
        title="Test Video",
        accept_qualities=[112, 80, 32],
        accept_descriptions=["1080P 高码率", "高清 1080P", "清晰 480P"],
        video_streams=[
            RemoteVideoStream(
                quality_id=112,
                quality_label="1080P 高码率",
                width=1920,
                height=1080,
                fps=30.0,
                codec="avc",
                codecs_raw="avc1.640028",
                bandwidth_bps=3000000,
                urls=["https://example.com/112.m4s"],
            )
        ],
    )
    aliases = BilibiliFetcher._quality_aliases_for(sniff)
    assert fetch_common.parse_quality_target("1080P 高码率", aliases) == 112
    assert fetch_common.parse_quality_target("高清 1080P", aliases) == 80
    assert fetch_common.parse_quality_target("112", aliases) == 112
    assert fetch_common.parse_quality_target("1080p+", aliases) == 112
    with pytest.raises(ValueError, match="Unsupported quality"):
        fetch_common.parse_quality_target("invalid_qn", aliases)


def _split_synthetic_dash(src_mp4: Path, out_dir: Path) -> tuple[bytes, bytes]:
    ffmpeg = resolve_ffmpeg()
    v_path = out_dir / "dash_v.mp4"
    a_path = out_dir / "dash_a.m4a"
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(src_mp4), "-an", "-c:v", "copy", str(v_path)],
        check=True,
    )
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(src_mp4), "-vn", "-c:a", "copy", str(a_path)],
        check=True,
    )
    return v_path.read_bytes(), a_path.read_bytes()


def test_fetch_bilibili_end_to_end_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth = create_synthetic_video(
        tmp_path / "synth.mp4",
        width=640,
        height=360,
        fps=25,
        duration_sec=2.0,
    )
    video_bytes, audio_bytes = _split_synthetic_dash(synth, tmp_path)
    cover_bytes = b"\xff\xd8\xff\xe0MOCKJPEG"

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/x/frontend/finger/spi" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": "b3_guest", "b_4": "b4_guest"}},
            )
        if "/x/web-interface/nav" in url:
            has_sess = "SESSDATA=" in request.headers.get("cookie", "")
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": has_sess,
                        "vipStatus": 0,
                        "wbi_img": {
                            "img_url": (
                                "https://i0.hdslb.com/bfs/wbi/"
                                "7cd084941338484aae1ad9425b84077c.png"
                            ),
                            "sub_url": (
                                "https://i0.hdslb.com/bfs/wbi/"
                                "4932caff0ff746eab6f01bf08b70ac45.png"
                            ),
                        },
                    },
                },
            )
        if "/x/web-interface/view" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1TEST12345",
                        "aid": 998877,
                        "cid": 112233,
                        "title": "测试视频: 演示/标题",
                        "desc": "demo description",
                        "duration": 2,
                        "pic": "https://i0.hdslb.com/bfs/archive/cover.jpg",
                        "owner": {"name": "Tester", "mid": 42},
                        "pages": [{"page": 1, "cid": 112233, "part": "P1", "duration": 2}],
                    },
                },
            )
        if "/x/player/wbi/playurl" in url:
            has_sess = "SESSDATA=" in request.headers.get("cookie", "")
            videos: list[dict[str, Any]] = [
                {
                    "id": 32,
                    "width": 640,
                    "height": 360,
                    "frameRate": "25",
                    "codecs": "avc1.64001F",
                    "bandwidth": 300000,
                    "baseUrl": "https://upos-sz-mirrorcoso1.bilivideo.com/v480.m4s",
                }
            ]
            if has_sess:
                videos.append(
                    {
                        "id": 80,
                        "width": 640,
                        "height": 360,
                        "frameRate": "25",
                        "codecs": "hev1.1.6.L120.90",
                        "bandwidth": 900000,
                        "baseUrl": "https://xy1.mcdn.bilivideo.cn:8082/v1080.m4s",
                        "backupUrl": ["https://upos-sz-mirrorhwo1.bilivideo.com/v1080.m4s"],
                    }
                )
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "accept_quality": [80, 64, 32, 16],
                        "accept_description": ["高清 1080P", "高清 720P", "清晰 480P", "流畅 360P"],
                        "dash": {
                            "video": videos,
                            "audio": [
                                {
                                    "id": 30280,
                                    "codecs": "mp4a.40.2",
                                    "bandwidth": 192000,
                                    "baseUrl": "https://upos-sz-mirrorcoso1.bilivideo.com/a192.m4s",
                                }
                            ],
                        },
                    },
                },
            )
        if "/x/player/wbi/v2" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "subtitle": {
                            "subtitles": [
                                {"lan": "zh-CN", "subtitle_url": "//aisubtitle.hdslb.com/sub.json"}
                            ]
                        }
                    },
                },
            )
        if "aisubtitle.hdslb.com" in url:
            return httpx.Response(
                200,
                json={"body": [{"from": 0.0, "to": 1.5, "content": "你好 B站"}]},
            )
        if "v1080.m4s" in url or "v480.m4s" in url:
            if "mcdn" in url:
                return httpx.Response(503)
            return httpx.Response(200, content=video_bytes)
        if "a192.m4s" in url:
            return httpx.Response(200, content=audio_bytes)
        if "cover.jpg" in url:
            return httpx.Response(200, content=cover_bytes)
        return httpx.Response(404)

    transport = httpx.MockTransport(_mock_handler)

    def _patched_open_client(
        self: BilibiliFetcher,
        cookies: dict[str, str],
        *,
        proxy: str | None = None,
        timeout: float = 20.0,
    ) -> httpx.Client:
        cl = httpx.Client(transport=transport, timeout=timeout, follow_redirects=True)
        for k, v in cookies.items():
            cl.cookies.set(k, v, domain=".bilibili.com")
        return cl

    monkeypatch.setattr(BilibiliFetcher, "_open_client", _patched_open_client)

    sniff_only = sniff_video("BV1TEST12345", cookies_from_browser=None)
    assert sniff_only.platform == "bilibili"
    assert sniff_only.video_id == "BV1TEST12345"
    assert sniff_only.returned_qualities == [32]

    guest_dir = tmp_path / "guest_dl"
    guest_res = download_video(
        "https://www.bilibili.com/video/BV1TEST12345",
        guest_dir,
        quality="best",
        cookies_from_browser=None,
    )
    assert guest_res.platform == "bilibili"
    assert guest_res.auth_state == "guest"
    assert guest_res.selected_quality_id == 32
    assert guest_res.quality_degraded is True
    assert "guest mode" in (guest_res.degrade_reason or "")
    assert Path(guest_res.output_path).exists()
    assert (guest_dir / "fetch_result.json").exists()
    assert (guest_dir / "sniff_result.json").exists()
    assert verify_fetch(guest_res).status == CheckStatus.WARN

    auth_dir = tmp_path / "auth_dl"
    auth_res = download_video(
        "BV1TEST12345",
        auth_dir,
        quality="1080p",
        codec="hevc",
        download_cover=True,
        download_subtitles=True,
        cookie_string="SESSDATA=valid_sess; buvid3=b3_user",
        cookies_from_browser=None,
    )
    assert auth_res.auth_state == "logged_in"
    assert auth_res.selected_quality_id == 80
    assert auth_res.quality_degraded is False
    assert auth_res.cover_path and Path(auth_res.cover_path).read_bytes() == cover_bytes
    assert len(auth_res.subtitle_paths) == 1
    assert "你好 B站" in Path(auth_res.subtitle_paths[0]).read_text(encoding="utf-8")
    assert verify_fetch(auth_res).status == CheckStatus.PASS

    audio_dir = tmp_path / "audio_dl"
    audio_res = download_video(
        "BV1TEST12345",
        audio_dir,
        audio_only=True,
        cookies_from_browser=None,
    )
    assert audio_res.audio_only is True
    assert Path(audio_res.output_path).suffix == ".m4a"
    assert verify_fetch(audio_res).status == CheckStatus.PASS


def test_ingest_routes_registered_fetcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synth = create_synthetic_video(tmp_path / "bili_src.mp4", duration_sec=1.5)
    called: list[str] = []

    def _fake_download_video(source: str, out_dir: Path, **kwargs: Any) -> FetchResult:
        called.append(source)
        dest = out_dir / "source.mp4"
        dest.write_bytes(synth.read_bytes())
        return FetchResult(
            platform="bilibili",
            provider="bilibili",
            source_input=source,
            resolved_url=source,
            video_id="BV1GJ411x7h7",
            title="Synthetic",
            requested_quality="best",
            output_path=str(dest),
            file_size_bytes=dest.stat().st_size,
        )

    monkeypatch.setattr(fetch_mod, "download_video", _fake_download_video)
    res = ingest("https://www.bilibili.com/video/BV1GJ411x7h7", tmp_path / "01_ingest")
    assert called == ["https://www.bilibili.com/video/BV1GJ411x7h7"]
    assert Path(res.audio_48k_path).exists()
    assert Path(res.audio_16k_mono_path).exists()


def test_cli_fetch_sniff_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sniff = VideoSniffResult(
        platform="bilibili",
        provider="bilibili",
        source_input="BV1GJ411x7h7",
        resolved_url="https://www.bilibili.com/video/BV1GJ411x7h7/",
        video_id="BV1GJ411x7h7",
        part_id="137649199",
        title="Mocked Video",
        duration_sec=12.0,
        auth_state="guest",
        auth_source="guest",
        accept_qualities=[80, 32],
        accept_descriptions=["高清 1080P", "清晰 480P"],
        returned_qualities=[32],
        video_streams=[
            RemoteVideoStream(
                quality_id=32,
                quality_label="清晰 480P",
                width=852,
                height=480,
                fps=25.0,
                codec="avc",
                codecs_raw="avc1.64001F",
                bandwidth_bps=500000,
                urls=["https://upos-sz-mirrorcoso1.bilivideo.com/v.m4s"],
            )
        ],
        audio_streams=[
            RemoteAudioStream(
                audio_id="30280",
                quality_label="192K AAC",
                codec="aac",
                codecs_raw="mp4a.40.2",
                bandwidth_bps=192000,
                urls=["https://upos-sz-mirrorcoso1.bilivideo.com/a.m4s"],
            )
        ],
        elapsed_sec=0.15,
    )
    monkeypatch.setattr("open_vivid_dub.cli.run_sniff_video", lambda *a, **kw: fake_sniff)

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["fetch", "BV1GJ411x7h7", "--sniff-only", "-o", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    assert "Mocked Video" in result.output
    assert "bilibili" in result.output
    assert "852x480" in result.output
    assert "192K AAC" in result.output


def test_ytdlp_fetcher_sniff_and_download_youtube_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth = create_synthetic_video(tmp_path / "yt_src.mp4", duration_sec=1.5, width=640, height=360)

    class _FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> _FakeYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def prepare_filename(self, info: dict[str, Any]) -> str:
            tmpl = str(self.opts["outtmpl"])
            stem = str(info.get("id", "source"))
            if "%(ext)s" in tmpl:
                return tmpl.replace("%(title).80B [%(id)s]", stem).replace("%(ext)s", "mp4")
            return tmpl

        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            info = {
                "id": "dQw4w9WgXcQ",
                "title": "Sample YouTube Talk",
                "description": "English science talk",
                "uploader": "Tech Channel",
                "uploader_id": "UC123",
                "duration": 1.5,
                "webpage_url": url,
                "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/maxresdefault.jpg",
                "extractor_key": "Youtube",
                "format_note": "1080p",
                "vcodec": "avc1.640028",
                "acodec": "mp4a.40.2",
                "formats": [
                    {
                        "format_id": "137",
                        "vcodec": "avc1.640028",
                        "acodec": "none",
                        "width": 1920,
                        "height": 1080,
                        "fps": 30,
                        "tbr": 2500,
                        "ext": "mp4",
                        "url": "https://example.com/1080.mp4",
                    },
                    {
                        "format_id": "136",
                        "vcodec": "avc1.4d401f",
                        "acodec": "none",
                        "width": 1280,
                        "height": 720,
                        "fps": 30,
                        "tbr": 1200,
                        "ext": "mp4",
                        "url": "https://example.com/720.mp4",
                    },
                    {
                        "format_id": "140",
                        "vcodec": "none",
                        "acodec": "mp4a.40.2",
                        "abr": 128,
                        "format_note": "medium",
                        "url": "https://example.com/140.m4a",
                    },
                ],
            }
            if download:
                out_file = Path(self.prepare_filename(info))
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(synth.read_bytes())
            return info

    class _FakeYtDlpModule:
        YoutubeDL = _FakeYDL

    monkeypatch.setitem(sys.modules, "yt_dlp", _FakeYtDlpModule)

    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    sniffed = sniff_video(yt_url, cookies_from_browser=None, output_dir=tmp_path / "sniff")
    assert sniffed.platform == "youtube"
    assert sniffed.provider == "yt_dlp"
    assert sniffed.video_id == "dQw4w9WgXcQ"
    assert sniffed.returned_qualities == [80, 64]
    assert sniffed.video_streams[0].quality_label == "1080P"
    assert len(sniffed.audio_streams) == 1
    assert (tmp_path / "sniff" / "sniff_result.json").is_file()

    dl = download_video(
        yt_url,
        tmp_path / "dl",
        quality="1080p",
        codec="avc",
        filename_stem="source",
        cookies_from_browser=None,
    )
    assert dl.platform == "youtube"
    assert dl.provider == "yt_dlp"
    assert Path(dl.output_path).is_file()
    assert verify_fetch(dl).status == CheckStatus.PASS
