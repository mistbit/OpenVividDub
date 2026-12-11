"""FastAPI application for OpenVividDub Studio (local-first Web UI backend)."""

from __future__ import annotations

import asyncio
import json
import platform
import shutil
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from open_vivid_dub.atoms.fetch import sniff_video
from open_vivid_dub.config import get_settings
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.providers.dubbers import DUBBER_REGISTRY, list_ui_dubber_metadata
from open_vivid_dub.providers.erasers import SUB_DETECTOR_REGISTRY, SUB_ERASER_REGISTRY
from open_vivid_dub.providers.separators import SEPARATOR_REGISTRY
from open_vivid_dub.providers.transcribers import TRANSCRIBER_REGISTRY
from open_vivid_dub.providers.translators import TRANSLATOR_REGISTRY
from open_vivid_dub.server.media import stream_local_file
from open_vivid_dub.server.models import (
    CreateJobRequest,
    CreateProjectRequest,
    JobRecord,
    ProjectDetail,
    ProjectSummary,
    ProviderOption,
    ReviewPayload,
    SniffRequest,
    SystemInfo,
    UpdateGlossaryRequest,
    UpdateRenderSettingsRequest,
    UpdateSegmentsRequest,
    UpdateSpeakersRequest,
)
from open_vivid_dub.server.runner import JobManager
from open_vivid_dub.server.store import ProjectStore

_ALLOWED_COVER_SUFFIXES = (
    "hdslb.com",
    "bilibili.com",
    "ytimg.com",
    "ggpht.com",
    "googleusercontent.com",
    "vimeocdn.com",
    "tedcdn.com",
    "twimg.com",
    "tiktokcdn.com",
)


def _default_web_dist_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "web" / "dist"


def _is_allowed_cover_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    return any(host == dom or host.endswith(f".{dom}") for dom in _ALLOWED_COVER_SUFFIXES)


def create_app(
    *,
    work_dir: Path | None = None,
    serve_static: bool = True,
    web_dist_dir: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI Studio application."""
    settings = get_settings()
    resolved_work = (work_dir or settings.work_dir).resolve()
    store = ProjectStore(resolved_work)
    jobs = JobManager(store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        jobs.start()
        try:
            yield
        finally:
            await jobs.shutdown()

    app = FastAPI(
        title="OpenVividDub Studio API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.jobs = jobs

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── System & Native Desktop Helpers ───────────────────────────────────

    @app.get("/api/system/info", response_model=SystemInfo)
    async def get_system_info() -> SystemInfo:
        s = get_settings()
        ffmpeg_ok = False
        try:
            resolve_ffmpeg()
            ffmpeg_ok = True
        except Exception:
            ffmpeg_ok = False
        return SystemInfo(
            platform=platform.system().lower(),
            work_dir=str(store.work_dir),
            ffmpeg_ready=ffmpeg_ok,
            llm_configured=bool(s.llm_api_key),
            hf_token_configured=bool(s.hf_token),
            providers={
                "separator": SEPARATOR_REGISTRY.list_names(),
                "asr": TRANSCRIBER_REGISTRY.list_names(),
                "translate": TRANSLATOR_REGISTRY.list_names(),
                "dub": DUBBER_REGISTRY.list_names(),
                "detect_subs": SUB_DETECTOR_REGISTRY.list_names(),
                "erase": SUB_ERASER_REGISTRY.list_names(),
            },
            dub_providers=[
                ProviderOption(
                    id=m.id,
                    label=m.label,
                    description=m.description,
                    recommended=m.recommended,
                    requires_clean_vocals=m.requires_clean_vocals,
                )
                for m in list_ui_dubber_metadata(default_provider=s.dub_provider)
            ],
            defaults={
                "separator": s.separator_provider,
                "asr": s.asr_provider,
                "translate": s.translate_provider,
                "translate_model": s.llm_model,
                "dub": s.dub_provider,
                "detect_subs": s.detect_subs_provider,
                "erase": s.erase_provider,
                "watermark_erase": s.watermark_erase_provider or "",
            },
        )

    @app.post("/api/system/pick-file")
    async def pick_local_video_file() -> dict[str, object]:
        """Open native macOS Finder dialog for zero-copy local video selection."""
        if platform.system() != "Darwin":
            raise HTTPException(
                status_code=501,
                detail="Native file picker is currently supported on macOS only.",
            )
        script = (
            'POSIX path of (choose file with prompt "选择要本地化的视频文件" '
            'of type {"public.movie"})'
        )
        proc = await asyncio.to_thread(
            subprocess.run,
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return {"cancelled": True, "path": None}
        chosen = proc.stdout.strip()
        if not chosen or not Path(chosen).is_file():
            return {"cancelled": True, "path": None}
        return {"cancelled": False, "path": chosen, "filename": Path(chosen).name}

    @app.post("/api/system/reveal")
    async def reveal_in_finder(payload: dict[str, str]) -> dict[str, bool]:
        raw = (payload.get("path") or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Missing path")
        target = Path(raw).expanduser().resolve()
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path does not exist")
        if platform.system() == "Darwin":
            cmd = ["open", "-R", str(target)] if target.is_file() else ["open", str(target)]
            await asyncio.to_thread(subprocess.run, cmd, check=False)
            return {"ok": True}
        return {"ok": False}

    # ── Remote Video Sniff (`ovd fetch`) ──────────────────────────────────

    @app.post("/api/fetch/sniff")
    async def sniff_remote_video(req: SniffRequest) -> dict[str, object]:
        url = req.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="请输入视频链接或 BV 号")
        try:
            res = await asyncio.to_thread(
                sniff_video,
                url,
                part=req.part,
                cookies_from_browser=req.cookies_from_browser,
                cookie_string=req.cookie_string,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = res.model_dump()
        if res.cover_url and _is_allowed_cover_url(res.cover_url):
            data["proxied_cover_url"] = f"/api/fetch/cover-proxy?url={res.cover_url}"
        else:
            data["proxied_cover_url"] = res.cover_url
        return data

    @app.get("/api/fetch/cover-proxy")
    async def proxy_cover_image(url: str = Query(..., min_length=8)) -> Response:
        """Proxy remote cover images (e.g. Bilibili hdslb.com) to bypass hotlink Referer checks."""
        if not _is_allowed_cover_url(url):
            raise HTTPException(status_code=400, detail="Cover host is not allowed")
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        }
        host = (urlparse(url).hostname or "").lower()
        if any(host == d or host.endswith(f".{d}") for d in ("bilibili.com", "hdslb.com")):
            headers["Referer"] = "https://www.bilibili.com/"
        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "image/jpeg")
                return Response(
                    content=resp.content,
                    media_type=ctype,
                    headers={"Cache-Control": "public, max-age=3600"},
                )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch cover: {exc}") from exc

    # ── Projects CRUD & Upload ────────────────────────────────────────────

    @app.get("/api/projects", response_model=list[ProjectSummary])
    async def list_projects() -> list[ProjectSummary]:
        return store.list_projects(job_lookup=jobs.active_job_lookup())

    @app.post("/api/projects/upload")
    async def upload_local_video(file: UploadFile = File(...)) -> dict[str, str]:  # noqa: B008
        uploads_dir = store.work_dir / "_uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename or "upload.mp4").name
        dst = uploads_dir / safe_name
        if dst.exists():
            stem = dst.stem
            suf = dst.suffix or ".mp4"
            idx = 1
            while (uploads_dir / f"{stem}_{idx}{suf}").exists():
                idx += 1
            dst = uploads_dir / f"{stem}_{idx}{suf}"
        with dst.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        return {"path": str(dst.resolve()), "filename": dst.name}

    @app.post("/api/projects", response_model=ProjectDetail)
    async def create_project(req: CreateProjectRequest) -> ProjectDetail:
        try:
            meta, _pdir = store.create_project(
                title=req.title,
                source_type=req.source_type,
                source_uri=req.source_uri,
                cover_url=req.cover_url,
                config=req.config,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_job: JobRecord | None = None
        if req.auto_start:
            kind = "fetch_and_run" if meta.source_type == "remote" else "run_pipeline"
            stop_after = "04_translate" if meta.config.pause_after_translate else None
            active_job = jobs.enqueue(
                meta.project_id,
                kind=kind,
                params={"resume": True, "stop_after": stop_after},
            )
        return store.build_detail(
            meta.project_id,
            active_job_id=active_job.job_id if active_job else None,
            active_job_status=active_job.status if active_job else None,
            active_job_stage=active_job.current_stage if active_job else None,
        )

    @app.get("/api/projects/{project_id}", response_model=ProjectDetail)
    async def get_project(project_id: str) -> ProjectDetail:
        lookup = jobs.active_job_lookup()
        jid, jstatus, jstage = lookup.get(project_id, (None, None, None))
        try:
            return store.build_detail(
                project_id,
                active_job_id=jid,
                active_job_status=jstatus,
                active_job_stage=jstage,
                failed_stage=jobs.latest_failed_stage(project_id),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str) -> dict[str, bool]:
        lookup = jobs.active_job_lookup()
        if project_id in lookup:
            raise HTTPException(status_code=409, detail="请先停止该项目正在运行或排队的任务")
        try:
            store.delete_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"deleted": True}

    # ── Studio Review & Editing ───────────────────────────────────────────

    @app.get("/api/projects/{project_id}/review", response_model=ReviewPayload)
    async def get_project_review(project_id: str) -> ReviewPayload:
        try:
            return store.get_review(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}/segments", response_model=ReviewPayload)
    async def patch_segments(project_id: str, req: UpdateSegmentsRequest) -> ReviewPayload:
        try:
            return store.update_segments(project_id, req.segments)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}/glossary", response_model=ReviewPayload)
    async def patch_glossary(project_id: str, req: UpdateGlossaryRequest) -> ReviewPayload:
        try:
            return store.update_glossary(project_id, req.glossary)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}/speakers", response_model=ReviewPayload)
    async def patch_speakers(project_id: str, req: UpdateSpeakersRequest) -> ReviewPayload:
        try:
            return store.update_speakers(project_id, req.speaker_names)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}/render-settings", response_model=ReviewPayload)
    async def patch_render_settings(
        project_id: str, req: UpdateRenderSettingsRequest
    ) -> ReviewPayload:
        try:
            return store.update_render_settings(
                project_id,
                bilingual=req.bilingual,
                box_backdrop=req.box_backdrop,
                burn_subtitles=req.burn_subtitles,
                video_bitrate=req.video_bitrate,
                subtitle_style=req.subtitle_style,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ── Jobs & SSE Stream ─────────────────────────────────────────────────

    @app.post("/api/projects/{project_id}/jobs", response_model=JobRecord)
    async def start_project_job(project_id: str, req: CreateJobRequest) -> JobRecord:
        try:
            meta, _ = store.load_meta(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        params: dict[str, object] = {
            "resume": req.resume,
            "stop_after": req.stop_after,
            "force_stages": list(req.force_stages),
            "auto_remix_render": req.auto_remix_render,
        }
        if req.kind == "redub_segments":
            seg_ids = req.segment_ids if req.segment_ids is not None else meta.dirty_dub_segment_ids
            params["segment_ids"] = list(seg_ids)

        kind = req.kind
        if kind == "run_pipeline" and meta.source_type == "remote" and not meta.local_source_path:
            kind = "fetch_and_run"
        return jobs.enqueue(project_id, kind=kind, params=params)

    @app.get("/api/jobs", response_model=list[JobRecord])
    async def list_jobs() -> list[JobRecord]:
        return jobs.list_jobs()

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    async def get_job(job_id: str) -> JobRecord:
        try:
            return jobs.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobRecord)
    async def cancel_job(job_id: str) -> JobRecord:
        try:
            return await jobs.cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/events")
    async def sse_events(request: Request) -> StreamingResponse:
        async def _gen() -> AsyncIterator[str]:
            async for event in jobs.subscribe():
                if await request.is_disconnected():
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ── Local Media Streaming (HTTP Range 206) ────────────────────────────

    @app.get("/api/projects/{project_id}/media/{kind}")
    async def get_project_media(project_id: str, kind: str, request: Request) -> StreamingResponse:
        try:
            path = store.resolve_media_path(project_id, kind)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return stream_local_file(request, path)

    @app.get("/api/projects/{project_id}/media/{kind}/{item_id}")
    async def get_project_media_item(
        project_id: str, kind: str, item_id: str, request: Request
    ) -> StreamingResponse:
        try:
            path = store.resolve_media_path(project_id, kind, item_id=item_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return stream_local_file(request, path)

    # ── Static Frontend Hosting (`web/dist`) ──────────────────────────────

    dist = (web_dist_dir or _default_web_dist_dir()).resolve()
    if serve_static and (dist / "index.html").is_file():
        assets_dir = dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> Response:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            cand = (dist / full_path).resolve()
            if full_path and cand.is_file() and cand.is_relative_to(dist):
                return FileResponse(cand)
            return FileResponse(dist / "index.html")

    return app
