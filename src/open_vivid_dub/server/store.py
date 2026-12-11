"""Filesystem-backed project store seamlessly compatible with CLI `work/` directories."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from open_vivid_dub.lang import normalize_lang_code
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.pipeline import (
    PipelineResult,
    inspect_pipeline_stages,
)
from open_vivid_dub.schemas import (
    AlignedDoc,
    DubManifest,
    EraseResult,
    IngestResult,
    MixResult,
    RenderResult,
    SeparateResult,
    SubtitleStyle,
    TranscriptDoc,
    TranslatedDoc,
)
from open_vivid_dub.server.models import (
    MediaTracksInfo,
    ProjectConfig,
    ProjectDetail,
    ProjectMeta,
    ProjectSummary,
    ReviewPayload,
    ReviewSegment,
    SegmentPatchItem,
    SpeakerView,
)

_IGNORED_TOP_DIRS = {"bench", "tmp", ".tmp", "__pycache__"}
_SLUG_RE = re.compile(r"[^a-zA-Z0-9\u4e00-\u9fff_-]+")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_slug(name: str) -> str:
    cleaned = _SLUG_RE.sub("_", name.strip()).strip("_")
    return cleaned[:48] or "project"


def _load_json[T](path: Path, model_cls: type[T]) -> T | None:
    if not path.is_file():
        return None
    try:
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))  # type: ignore[attr-defined]
    except Exception:
        return None


def _is_project_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    return any(
        (d / marker).is_file()
        for marker in (
            "project.json",
            "pipeline_result.json",
            "01_ingest/ingest_result.json",
            "03_transcribe/transcript.json",
            "08_render/render_result.json",
        )
    )


class ProjectStore:
    """Discovers, creates, inspects, and mutates localization projects under `work_dir`."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _discover_project_dirs(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        if not self.work_dir.is_dir():
            return found

        for child in sorted(self.work_dir.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name in _IGNORED_TOP_DIRS:
                continue
            if _is_project_dir(child):
                meta = _load_json(child / "project.json", ProjectMeta)
                pid = meta.project_id if meta is not None else child.name
                found[pid] = child
                continue
            # Also discover 1-level nested CLI output dirs like `work/demo_gravity_5min/out`
            for sub in sorted(child.iterdir()):
                if sub.is_dir() and not sub.name.startswith(".") and _is_project_dir(sub):
                    meta = _load_json(sub / "project.json", ProjectMeta)
                    pid = meta.project_id if meta is not None else f"{child.name}__{sub.name}"
                    found[pid] = sub
        return found

    def resolve_dir(self, project_id: str) -> Path:
        found = self._discover_project_dirs()
        if project_id not in found:
            raise KeyError(f"Project not found: {project_id}")
        return found[project_id]

    def _infer_meta(self, project_id: str, pdir: Path) -> ProjectMeta:
        existing = _load_json(pdir / "project.json", ProjectMeta)
        if existing is not None:
            return existing

        pipe_res = _load_json(pdir / "pipeline_result.json", PipelineResult)
        ingest_res = _load_json(pdir / "01_ingest" / "ingest_result.json", IngestResult)
        render_res = _load_json(pdir / "08_render" / "render_result.json", RenderResult)
        tr_doc = _load_json(pdir / "03_transcribe" / "transcript.json", TranscriptDoc)
        tl_doc = self._find_translation_doc(pdir, "en")

        source_uri = ""
        local_source_path: str | None = None
        if ingest_res is not None:
            source_uri = ingest_res.source_uri
            if Path(ingest_res.video_path).is_file():
                local_source_path = ingest_res.video_path
        elif pipe_res is not None:
            source_uri = pipe_res.source_uri

        source_type = (
            "remote"
            if source_uri.startswith(("http://", "https://")) or source_uri.upper().startswith("BV")
            else "local"
        )
        title = pdir.parent.name if pdir.name == "out" else pdir.name
        if local_source_path and title in {"out", "run_output"}:
            title = Path(local_source_path).stem

        raw_src = tl_doc.source_lang if tl_doc else (tr_doc.language if tr_doc else "zh")
        inferred_src = normalize_lang_code(raw_src, default="zh")
        if inferred_src not in {"zh", "en"}:
            inferred_src = "zh"
        default_tgt = "zh" if inferred_src == "en" else "en"
        raw_tgt = tl_doc.target_lang if tl_doc else default_tgt
        inferred_tgt = normalize_lang_code(raw_tgt, default=default_tgt)
        if inferred_tgt not in {"zh", "en"}:
            inferred_tgt = default_tgt

        mtime = datetime.fromtimestamp(pdir.stat().st_mtime, tz=UTC).isoformat()
        cfg = ProjectConfig(
            solution=pipe_res.solution if pipe_res else "full",
            source_lang=inferred_src,  # type: ignore[arg-type]
            target_lang=inferred_tgt,  # type: ignore[arg-type]
            burn_subtitles=(
                render_res.burned_subtitles
                if render_res is not None and render_res.burned_subtitles is not None
                else False
            ),
            glossary=dict(tl_doc.glossary) if tl_doc else {},
            pause_after_translate=False,
        )
        return ProjectMeta(
            project_id=project_id,
            title=title,
            source_type=source_type,  # type: ignore[arg-type]
            source_uri=source_uri or str(pdir),
            local_source_path=local_source_path,
            created_at=mtime,
            updated_at=mtime,
            config=cfg,
        )

    def load_meta(self, project_id: str) -> tuple[ProjectMeta, Path]:
        pdir = self.resolve_dir(project_id)
        return self._infer_meta(project_id, pdir), pdir

    def save_meta(self, meta: ProjectMeta, pdir: Path) -> ProjectMeta:
        updated = meta.model_copy(update={"updated_at": _now_iso()})
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "project.json").write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        return updated

    def create_project(
        self,
        *,
        title: str | None,
        source_type: str,
        source_uri: str,
        cover_url: str | None,
        config: ProjectConfig,
    ) -> tuple[ProjectMeta, Path]:
        if source_type == "local":
            src = Path(source_uri).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"本地视频文件不存在: {src}")
            resolved_uri = str(src)
            local_path: str | None = str(src)
            default_title = src.stem
        else:
            resolved_uri = source_uri.strip()
            local_path = None
            default_title = resolved_uri.split("/")[-1][:40] or "remote_video"

        final_title = (title or "").strip() or default_title
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _safe_slug(final_title)
        short_hash = hashlib.sha1(f"{resolved_uri}:{ts}".encode()).hexdigest()[:6]
        project_id = f"{slug}_{short_hash}"
        pdir = (self.work_dir / project_id).resolve()
        pdir.mkdir(parents=True, exist_ok=True)

        now = _now_iso()
        meta = ProjectMeta(
            project_id=project_id,
            title=final_title,
            source_type="remote" if source_type == "remote" else "local",
            source_uri=resolved_uri,
            local_source_path=local_path,
            cover_url=cover_url,
            created_at=now,
            updated_at=now,
            config=config,
        )
        self.save_meta(meta, pdir)
        return meta, pdir

    def delete_project(self, project_id: str) -> None:
        pdir = self.resolve_dir(project_id)
        if not pdir.is_relative_to(self.work_dir):
            raise ValueError("Refusing to delete directory outside workspace")
        shutil.rmtree(pdir)

    def _find_translation_doc(self, pdir: Path, target_lang: str) -> TranslatedDoc | None:
        tdir = pdir / "04_translate"
        exact = _load_json(tdir / f"translation_{target_lang}.json", TranslatedDoc)
        if exact is not None:
            return exact
        if tdir.is_dir():
            for cand in sorted(tdir.glob("translation_*.json")):
                doc = _load_json(cand, TranslatedDoc)
                if doc is not None:
                    return doc
        return None

    def _find_translation_path(self, pdir: Path, target_lang: str) -> Path:
        tdir = pdir / "04_translate"
        exact = tdir / f"translation_{target_lang}.json"
        if exact.is_file():
            return exact
        if tdir.is_dir():
            cands = sorted(tdir.glob("translation_*.json"))
            if cands:
                return cands[0]
        return exact

    def _find_source_video(self, meta: ProjectMeta, pdir: Path) -> Path | None:
        ingest_res = _load_json(pdir / "01_ingest" / "ingest_result.json", IngestResult)
        if ingest_res and Path(ingest_res.video_path).is_file():
            return Path(ingest_res.video_path)
        if meta.local_source_path and Path(meta.local_source_path).is_file():
            return Path(meta.local_source_path)
        fetch_dir = pdir / "00_fetch"
        if fetch_dir.is_dir():
            for ext in ("*.mp4", "*.mkv", "*.mov", "*.webm"):
                matches = sorted(fetch_dir.glob(ext))
                if matches:
                    return matches[0]
        return None

    def ensure_thumbnail(self, meta: ProjectMeta, pdir: Path) -> Path | None:
        thumb = pdir / "thumbnail.jpg"
        if thumb.is_file() and thumb.stat().st_size > 0:
            return thumb

        # Check downloaded cover image from fetch
        fetch_dir = pdir / "00_fetch"
        if fetch_dir.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                covers = sorted(fetch_dir.glob(ext))
                if covers:
                    return covers[0]

        render_res = _load_json(pdir / "08_render" / "render_result.json", RenderResult)
        video_cand = (
            Path(render_res.output_video_path)
            if render_res and Path(render_res.output_video_path).is_file()
            else self._find_source_video(meta, pdir)
        )
        if video_cand is None or not video_cand.is_file():
            return None

        try:
            ffmpeg = resolve_ffmpeg()
            ingest_res = _load_json(pdir / "01_ingest" / "ingest_result.json", IngestResult)
            dur = ingest_res.media_info.duration_sec if ingest_res else 0.0
            seek_sec = min(15.0, max(2.0, dur * 0.08)) if dur > 4.0 else 0.5
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{seek_sec:.2f}",
                    "-i",
                    str(video_cand),
                    "-vf",
                    "thumbnail=30,scale='min(640,iw)':-2",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "4",
                    str(thumb),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and thumb.is_file() and thumb.stat().st_size > 0:
                return thumb
            # Fallback to frame 0 for very short videos
            proc0 = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(video_cand),
                    "-vframes",
                    "1",
                    "-vf",
                    "scale='min(640,iw)':-2",
                    "-q:v",
                    "4",
                    str(thumb),
                ],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            if proc0.returncode == 0 and thumb.is_file() and thumb.stat().st_size > 0:
                return thumb
        except Exception:
            return None
        return None

    def get_media_tracks(self, meta: ProjectMeta, pdir: Path) -> MediaTracksInfo:
        pid = meta.project_id
        ingest_res = _load_json(pdir / "01_ingest" / "ingest_result.json", IngestResult)
        sep_res = _load_json(pdir / "02_separate" / "separate_result.json", SeparateResult)
        mix_res = _load_json(pdir / "06_mix" / "mix_result.json", MixResult)
        erase_res = _load_json(pdir / "07_erase" / "erase_result.json", EraseResult)
        render_res = _load_json(pdir / "08_render" / "render_result.json", RenderResult)

        def _url(kind: str, p: Path | None) -> str | None:
            if p is None or not p.is_file():
                return None
            mtime = int(p.stat().st_mtime)
            return f"/api/projects/{pid}/media/{kind}?v={mtime}"

        src_vid = self._find_source_video(meta, pdir)
        clean_vid = Path(erase_res.clean_video_path) if erase_res else None
        final_vid = Path(render_res.output_video_path) if render_res else None
        src_aud = Path(ingest_res.audio_48k_path) if ingest_res else None
        voc_aud = Path(sep_res.vocals_path) if sep_res else None
        bgm_aud = Path(sep_res.bgm_path) if sep_res else None
        dub_aud = Path(mix_res.dubbed_audio_path) if mix_res else None

        return MediaTracksInfo(
            source_video=_url("source_video", src_vid),
            clean_video=_url("clean_video", clean_vid),
            final_video=_url("final_video", final_vid),
            source_audio=_url("source_audio", src_aud),
            vocals=_url("vocals", voc_aud),
            bgm=_url("bgm", bgm_aud),
            dubbed_audio=_url("dubbed_audio", dub_aud),
            srt_path=render_res.srt_path if render_res else None,
            ass_path=render_res.ass_path if render_res else None,
        )

    def resolve_media_path(self, project_id: str, kind: str, item_id: str | None = None) -> Path:
        meta, pdir = self.load_meta(project_id)
        if kind == "thumbnail":
            thumb = self.ensure_thumbnail(meta, pdir)
            if thumb is None:
                raise FileNotFoundError("Thumbnail not available")
            return thumb
        if kind == "source_video":
            src = self._find_source_video(meta, pdir)
            if src is None:
                raise FileNotFoundError("Source video not found")
            return src
        if kind == "clean_video":
            res = _load_json(pdir / "07_erase" / "erase_result.json", EraseResult)
            if res and Path(res.clean_video_path).is_file():
                return Path(res.clean_video_path)
            raise FileNotFoundError("Clean video not found")
        if kind == "final_video":
            res = _load_json(pdir / "08_render" / "render_result.json", RenderResult)
            if res and Path(res.output_video_path).is_file():
                return Path(res.output_video_path)
            raise FileNotFoundError("Final video not found")
        if kind == "source_audio":
            res = _load_json(pdir / "01_ingest" / "ingest_result.json", IngestResult)
            if res and Path(res.audio_48k_path).is_file():
                return Path(res.audio_48k_path)
            raise FileNotFoundError("Source audio not found")
        if kind == "vocals":
            res = _load_json(pdir / "02_separate" / "separate_result.json", SeparateResult)
            if res and Path(res.vocals_path).is_file():
                return Path(res.vocals_path)
            raise FileNotFoundError("Vocals track not found")
        if kind == "bgm":
            res = _load_json(pdir / "02_separate" / "separate_result.json", SeparateResult)
            if res and Path(res.bgm_path).is_file():
                return Path(res.bgm_path)
            raise FileNotFoundError("BGM track not found")
        if kind == "dubbed_audio":
            res = _load_json(pdir / "06_mix" / "mix_result.json", MixResult)
            if res and Path(res.dubbed_audio_path).is_file():
                return Path(res.dubbed_audio_path)
            raise FileNotFoundError("Dubbed audio not found")
        if kind == "speaker_ref" and item_id:
            safe_id = Path(item_id).name
            tr_doc = _load_json(pdir / "03_transcribe" / "transcript.json", TranscriptDoc)
            if tr_doc:
                for ref in tr_doc.speaker_refs:
                    if ref.speaker_id == safe_id and Path(ref.audio_path).is_file():
                        return Path(ref.audio_path)
            cand = pdir / "03_transcribe" / "speaker_refs" / f"{safe_id}.wav"
            if cand.is_file():
                return cand
            raise FileNotFoundError(f"Speaker ref not found: {safe_id}")
        if kind == "dub_segment" and item_id:
            safe_id = Path(item_id).name
            dub_doc = _load_json(pdir / "05_dub" / "dub_manifest.json", DubManifest)
            if dub_doc:
                for seg in dub_doc.segments:
                    if seg.segment_id == safe_id and Path(seg.audio_path).is_file():
                        return Path(seg.audio_path)
            cand = pdir / "05_dub" / "segments" / f"{safe_id}.wav"
            if cand.is_file():
                return cand
            raise FileNotFoundError(f"Dub segment audio not found: {safe_id}")
        raise FileNotFoundError(f"Unknown media kind: {kind}")

    def build_summary(
        self,
        meta: ProjectMeta,
        pdir: Path,
        *,
        active_job_id: str | None = None,
        active_job_status: str | None = None,
        active_job_stage: str | None = None,
        failed_stage: str | None = None,
    ) -> ProjectSummary:
        stages = inspect_pipeline_stages(
            pdir,
            solution=meta.config.solution,
            target_lang=meta.config.target_lang,
            skip_separate=meta.config.skip_separate,
            erase_hardsubs=meta.config.erase_hardsubs,
            erase_watermark=meta.config.erase_watermark,
            stale_stages=set(meta.stale_stages),
            running_stage=active_job_stage if active_job_status == "running" else None,
            failed_stage=failed_stage,
        )
        ingest_res = _load_json(pdir / "01_ingest" / "ingest_result.json", IngestResult)
        tl_doc = self._find_translation_doc(pdir, meta.config.target_lang)
        dub_doc = _load_json(pdir / "05_dub" / "dub_manifest.json", DubManifest)
        erase_res = _load_json(pdir / "07_erase" / "erase_result.json", EraseResult)
        render_res = _load_json(pdir / "08_render" / "render_result.json", RenderResult)

        dur = ingest_res.media_info.duration_sec if ingest_res else None
        width = (
            ingest_res.media_info.video.width
            if ingest_res and ingest_res.media_info.video
            else None
        )
        height = (
            ingest_res.media_info.video.height
            if ingest_res and ingest_res.media_info.video
            else None
        )
        total_elapsed = round(sum(s.elapsed_sec or 0.0 for s in stages), 2)
        total_cost = round(
            (tl_doc.estimated_cost_cny if tl_doc else 0.0)
            + (dub_doc.estimated_cost_cny if dub_doc else 0.0)
            + (erase_res.estimated_cost_cny if erase_res else 0.0),
            4,
        )

        active_stages = [s for s in stages if s.status != "skipped"]
        completed_stages = sum(1 for s in active_stages if s.status == "completed")

        thumb = self.ensure_thumbnail(meta, pdir)
        thumb_url: str | None = None
        if thumb is not None:
            v_ts = int(thumb.stat().st_mtime)
            thumb_url = f"/api/projects/{meta.project_id}/media/thumbnail?v={v_ts}"
        elif meta.cover_url:
            thumb_url = f"/api/fetch/cover-proxy?url={meta.cover_url}"

        return ProjectSummary(
            project_id=meta.project_id,
            title=meta.title,
            dir_path=str(pdir),
            source_type=meta.source_type,
            source_uri=meta.source_uri,
            solution=meta.config.solution,
            source_lang=meta.config.source_lang,
            target_lang=meta.config.target_lang,
            category=meta.config.category,
            created_at=meta.created_at,
            updated_at=meta.updated_at,
            duration_sec=dur,
            width=width,
            height=height,
            thumbnail_url=thumb_url,
            total_elapsed_sec=total_elapsed,
            estimated_cost_cny=total_cost,
            stages=stages,
            completed_stages=completed_stages,
            total_stages=len(active_stages),
            has_final_video=bool(render_res and Path(render_res.output_video_path).is_file()),
            dirty_dub_count=len(meta.dirty_dub_segment_ids),
            stale_stages=list(meta.stale_stages),
            active_job_id=active_job_id,
            active_job_status=active_job_status,  # type: ignore[arg-type]
            active_job_stage=active_job_stage,
        )

    def build_detail(
        self,
        project_id: str,
        *,
        active_job_id: str | None = None,
        active_job_status: str | None = None,
        active_job_stage: str | None = None,
        failed_stage: str | None = None,
    ) -> ProjectDetail:
        meta, pdir = self.load_meta(project_id)
        summary = self.build_summary(
            meta,
            pdir,
            active_job_id=active_job_id,
            active_job_status=active_job_status,
            active_job_stage=active_job_stage,
            failed_stage=failed_stage,
        )
        return ProjectDetail(
            **summary.model_dump(),
            config=meta.config,
            speaker_names=dict(meta.speaker_names),
            dirty_dub_segment_ids=list(meta.dirty_dub_segment_ids),
            media_tracks=self.get_media_tracks(meta, pdir),
        )

    def list_projects(
        self,
        job_lookup: dict[str, tuple[str, str, str | None]] | None = None,
    ) -> list[ProjectSummary]:
        found = self._discover_project_dirs()
        items: list[ProjectSummary] = []
        lookup = job_lookup or {}
        for pid, pdir in found.items():
            meta = self._infer_meta(pid, pdir)
            jid, jstatus, jstage = lookup.get(pid, (None, None, None))
            items.append(
                self.build_summary(
                    meta,
                    pdir,
                    active_job_id=jid,
                    active_job_status=jstatus,
                    active_job_stage=jstage,
                )
            )
        items.sort(key=lambda x: x.updated_at, reverse=True)
        return items

    def get_review(self, project_id: str) -> ReviewPayload:
        meta, pdir = self.load_meta(project_id)
        tr_doc = _load_json(pdir / "03_transcribe" / "transcript.json", TranscriptDoc)
        tl_doc = self._find_translation_doc(pdir, meta.config.target_lang)
        dub_doc = _load_json(pdir / "05_dub" / "dub_manifest.json", DubManifest)
        mix_res = _load_json(pdir / "06_mix" / "mix_result.json", MixResult)
        erase_res = _load_json(pdir / "07_erase" / "erase_result.json", EraseResult)
        render_res = _load_json(pdir / "08_render" / "render_result.json", RenderResult)
        aligned_doc = (
            _load_json(Path(mix_res.aligned_doc_path), AlignedDoc) if mix_res is not None else None
        )

        dub_by_id = {s.segment_id: s for s in (dub_doc.segments if dub_doc else [])}
        aligned_by_id = {s.segment_id: s for s in (aligned_doc.segments if aligned_doc else [])}
        dirty_set = set(meta.dirty_dub_segment_ids)

        segments: list[ReviewSegment] = []
        speaker_counts: dict[str, int] = {}

        if tl_doc is not None and tl_doc.segments:
            tr_by_id = {s.segment_id: s for s in (tr_doc.segments if tr_doc else [])}
            for idx, tseg in enumerate(tl_doc.segments, start=1):
                sid = tseg.segment_id
                dseg = dub_by_id.get(sid)
                aseg = aligned_by_id.get(sid)
                base_seg = tr_by_id.get(sid)
                spk = tseg.speaker_id or (base_seg.speaker_id if base_seg else "SPEAKER_00")
                speaker_counts[spk] = speaker_counts.get(spk, 0) + 1

                dub_path = Path(dseg.audio_path) if dseg and dseg.audio_path else None
                has_dub = bool(dub_path and dub_path.is_file())
                dub_url = (
                    f"/api/projects/{project_id}/media/dub_segment/{sid}?v={int(dub_path.stat().st_mtime)}"
                    if has_dub and dub_path is not None
                    else None
                )
                segments.append(
                    ReviewSegment(
                        segment_id=sid,
                        index=idx,
                        start_sec=tseg.start_sec,
                        end_sec=tseg.end_sec,
                        aligned_start_sec=aseg.start_sec if aseg else None,
                        aligned_end_sec=aseg.end_sec if aseg else None,
                        speaker_id=spk,
                        source_text=tseg.source_text,
                        translated_text=tseg.translated_text,
                        target_duration_sec=tseg.target_duration_sec,
                        estimated_speed_ratio=tseg.estimated_speed_ratio,
                        applied_speed_ratio=aseg.applied_speed_ratio if aseg else None,
                        dub_duration_sec=dseg.actual_duration_sec if dseg else None,
                        has_dub_audio=has_dub,
                        dub_audio_url=dub_url,
                        is_dirty=sid in dirty_set,
                    )
                )
        elif tr_doc is not None:
            for idx, seg in enumerate(tr_doc.segments, start=1):
                speaker_counts[seg.speaker_id] = speaker_counts.get(seg.speaker_id, 0) + 1
                segments.append(
                    ReviewSegment(
                        segment_id=seg.segment_id,
                        index=idx,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        speaker_id=seg.speaker_id,
                        source_text=seg.text,
                        translated_text="",
                        target_duration_sec=round(max(0.1, seg.end_sec - seg.start_sec), 3),
                        is_dirty=seg.segment_id in dirty_set,
                    )
                )

        # Build speaker views
        speakers: list[SpeakerView] = []
        seen_spk: set[str] = set()
        if tr_doc is not None:
            for ref in tr_doc.speaker_refs:
                seen_spk.add(ref.speaker_id)
                rp = Path(ref.audio_path)
                has_ref = rp.is_file()
                speakers.append(
                    SpeakerView(
                        speaker_id=ref.speaker_id,
                        display_name=meta.speaker_names.get(ref.speaker_id, ref.speaker_id),
                        duration_sec=ref.duration_sec,
                        estimated_snr_db=ref.estimated_snr_db,
                        segment_count=speaker_counts.get(ref.speaker_id, 0),
                        has_ref_audio=has_ref,
                        ref_audio_url=(
                            f"/api/projects/{project_id}/media/speaker_ref/{ref.speaker_id}?v={int(rp.stat().st_mtime)}"
                            if has_ref
                            else None
                        ),
                    )
                )
        for spk_id, cnt in sorted(speaker_counts.items()):
            if spk_id not in seen_spk:
                speakers.append(
                    SpeakerView(
                        speaker_id=spk_id,
                        display_name=meta.speaker_names.get(spk_id, spk_id),
                        segment_count=cnt,
                    )
                )

        glossary = dict(tl_doc.glossary if tl_doc else meta.config.glossary)
        # Keep project config glossary overrides visible
        for k, v in meta.config.glossary.items():
            glossary[k] = v

        return ReviewPayload(
            project_id=project_id,
            source_lang=tl_doc.source_lang if tl_doc else meta.config.source_lang,
            target_lang=tl_doc.target_lang if tl_doc else meta.config.target_lang,
            has_transcript=tr_doc is not None,
            has_translation=tl_doc is not None,
            has_dub=dub_doc is not None,
            has_mix=mix_res is not None,
            has_erase=bool(erase_res and Path(erase_res.clean_video_path).is_file()),
            has_render=bool(render_res and Path(render_res.output_video_path).is_file()),
            segments=segments,
            speakers=speakers,
            glossary=glossary,
            dirty_dub_segment_ids=list(meta.dirty_dub_segment_ids),
            stale_stages=list(meta.stale_stages),
            subtitle_style=meta.config.subtitle_style,
            bilingual=meta.config.bilingual,
            box_backdrop=meta.config.box_backdrop,
            burn_subtitles=meta.config.burn_subtitles,
            rendered_burn_subtitles=(
                render_res.burned_subtitles
                if render_res is not None and render_res.burned_subtitles is not None
                else (meta.config.burn_subtitles if render_res is not None else None)
            ),
            video_bitrate=meta.config.video_bitrate,
            media_tracks=self.get_media_tracks(meta, pdir),
        )

    def update_segments(
        self, project_id: str, patches: list[SegmentPatchItem]
    ) -> ReviewPayload:
        meta, pdir = self.load_meta(project_id)
        patch_map = {p.segment_id: p for p in patches}
        if not patch_map:
            return self.get_review(project_id)

        tr_path = pdir / "03_transcribe" / "transcript.json"
        tr_doc = _load_json(tr_path, TranscriptDoc)
        tl_path = self._find_translation_path(pdir, meta.config.target_lang)
        tl_doc = _load_json(tl_path, TranslatedDoc)
        dub_exists = (pdir / "05_dub" / "dub_manifest.json").is_file()
        mix_exists = (pdir / "06_mix" / "mix_result.json").is_file()
        render_exists = (pdir / "08_render" / "render_result.json").is_file()

        dirty_set = set(meta.dirty_dub_segment_ids)
        stale_set = set(meta.stale_stages)

        if tr_doc is not None:
            tr_changed = False
            new_tr_segs = []
            for seg in tr_doc.segments:
                p = patch_map.get(seg.segment_id)
                if p is not None:
                    upd: dict[str, object] = {}
                    if p.source_text is not None and p.source_text != seg.text:
                        upd["text"] = p.source_text
                    if p.speaker_id is not None and p.speaker_id != seg.speaker_id:
                        upd["speaker_id"] = p.speaker_id
                    if upd:
                        seg = seg.model_copy(update=upd)
                        tr_changed = True
                new_tr_segs.append(seg)
            if tr_changed:
                tr_doc = tr_doc.model_copy(update={"segments": new_tr_segs})
                tr_path.write_text(tr_doc.model_dump_json(indent=2), encoding="utf-8")

        if tl_doc is not None:
            tl_changed = False
            new_tl_segs = []
            for seg in tl_doc.segments:
                p = patch_map.get(seg.segment_id)
                if p is not None:
                    upd = {}
                    need_redub = False
                    if p.source_text is not None and p.source_text != seg.source_text:
                        upd["source_text"] = p.source_text
                    if p.translated_text is not None and p.translated_text != seg.translated_text:
                        upd["translated_text"] = p.translated_text
                        need_redub = True
                    if p.speaker_id is not None and p.speaker_id != seg.speaker_id:
                        upd["speaker_id"] = p.speaker_id
                        need_redub = True
                    if upd:
                        seg = seg.model_copy(update=upd)
                        tl_changed = True
                        if need_redub and meta.config.solution in {"full", "dub"}:
                            dirty_set.add(seg.segment_id)
                            if dub_exists:
                                stale_set.add("05_dub")
                            if mix_exists:
                                stale_set.add("06_mix")
                        if render_exists:
                            stale_set.add("08_render")
                new_tl_segs.append(seg)
            if tl_changed:
                tl_doc = tl_doc.model_copy(update={"segments": new_tl_segs})
                tl_path.write_text(tl_doc.model_dump_json(indent=2), encoding="utf-8")

            # Also keep aligned_<lang>.json text in sync if it exists (for sub-only re-renders)
            mix_res = _load_json(pdir / "06_mix" / "mix_result.json", MixResult)
            if mix_res is not None:
                ap = Path(mix_res.aligned_doc_path)
                aligned = _load_json(ap, AlignedDoc)
                if aligned is not None:
                    a_changed = False
                    new_a = []
                    for aseg in aligned.segments:
                        p = patch_map.get(aseg.segment_id)
                        if p is not None:
                            upd = {}
                            if p.source_text is not None and p.source_text != aseg.source_text:
                                upd["source_text"] = p.source_text
                            if (
                                p.translated_text is not None
                                and p.translated_text != aseg.translated_text
                            ):
                                upd["translated_text"] = p.translated_text
                            if p.speaker_id is not None and p.speaker_id != aseg.speaker_id:
                                upd["speaker_id"] = p.speaker_id
                            if upd:
                                aseg = aseg.model_copy(update=upd)
                                a_changed = True
                        new_a.append(aseg)
                    if a_changed:
                        aligned = aligned.model_copy(update={"segments": new_a})
                        ap.write_text(aligned.model_dump_json(indent=2), encoding="utf-8")

        meta = meta.model_copy(
            update={
                "dirty_dub_segment_ids": sorted(dirty_set),
                "stale_stages": sorted(stale_set),
            }
        )
        self.save_meta(meta, pdir)
        return self.get_review(project_id)

    def update_glossary(self, project_id: str, glossary: dict[str, str]) -> ReviewPayload:
        meta, pdir = self.load_meta(project_id)
        cleaned = {k.strip(): v.strip() for k, v in glossary.items() if k.strip() and v.strip()}
        cfg = meta.config.model_copy(update={"glossary": cleaned})
        meta = meta.model_copy(update={"config": cfg})
        self.save_meta(meta, pdir)
        return self.get_review(project_id)

    def update_speakers(self, project_id: str, speaker_names: dict[str, str]) -> ReviewPayload:
        meta, pdir = self.load_meta(project_id)
        merged = dict(meta.speaker_names)
        for k, v in speaker_names.items():
            if v.strip():
                merged[k] = v.strip()
            else:
                merged.pop(k, None)
        meta = meta.model_copy(update={"speaker_names": merged})
        self.save_meta(meta, pdir)
        return self.get_review(project_id)

    def update_render_settings(
        self,
        project_id: str,
        *,
        bilingual: bool | None = None,
        box_backdrop: bool | None = None,
        burn_subtitles: bool | None = None,
        video_bitrate: str | None = None,
        subtitle_style: SubtitleStyle | None = None,
    ) -> ReviewPayload:
        meta, pdir = self.load_meta(project_id)
        cfg_upd: dict[str, object] = {}
        if bilingual is not None:
            cfg_upd["bilingual"] = bilingual
        if box_backdrop is not None:
            cfg_upd["box_backdrop"] = box_backdrop
        if burn_subtitles is not None:
            cfg_upd["burn_subtitles"] = burn_subtitles
        if video_bitrate is not None:
            cfg_upd["video_bitrate"] = video_bitrate.strip() or None
        if subtitle_style is not None:
            cfg_upd["subtitle_style"] = subtitle_style
        new_cfg = meta.config.model_copy(update=cfg_upd)
        if bilingual is not None:
            updated_style = new_cfg.subtitle_style.model_copy(update={"bilingual": bilingual})
            new_cfg = new_cfg.model_copy(update={"subtitle_style": updated_style})
        stale_set = set(meta.stale_stages)
        if (pdir / "08_render" / "render_result.json").is_file():
            stale_set.add("08_render")
        meta = meta.model_copy(update={"config": new_cfg, "stale_stages": sorted(stale_set)})
        self.save_meta(meta, pdir)
        return self.get_review(project_id)

    def mark_stages_clean(
        self,
        project_id: str,
        stages_cleaned: set[str],
        *,
        cleaned_dub_segments: set[str] | None = None,
        local_source_path: str | None = None,
    ) -> None:
        meta, pdir = self.load_meta(project_id)
        stale_set = set(meta.stale_stages) - stages_cleaned
        dirty_set = set(meta.dirty_dub_segment_ids)
        if cleaned_dub_segments is not None:
            dirty_set -= cleaned_dub_segments
        elif "05_dub" in stages_cleaned:
            dirty_set.clear()
        upd: dict[str, object] = {
            "stale_stages": sorted(stale_set),
            "dirty_dub_segment_ids": sorted(dirty_set),
        }
        if local_source_path:
            upd["local_source_path"] = local_source_path
        self.save_meta(meta.model_copy(update=upd), pdir)
