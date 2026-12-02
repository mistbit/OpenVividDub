"""Single-machine serial job queue with isolated subprocess execution and SSE broadcast."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from open_vivid_dub.pipeline import STAGE_DEFS
from open_vivid_dub.server.models import JobKind, JobRecord
from open_vivid_dub.server.store import ProjectStore
from open_vivid_dub.server.worker_entry import EVENT_PREFIX

_STAGE_INDEX = {sid: idx for idx, (sid, _, _) in enumerate(STAGE_DEFS)}
_MAX_LOG_LINES = 400


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class JobManager:
    """Runs heavy localization jobs strictly serially (concurrency=1) in isolated subprocesses."""

    def __init__(self, store: ProjectStore) -> None:
        self.store = store
        self._jobs: dict[str, JobRecord] = {}
        self._job_order: list[str] = []
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._worker_task: asyncio.Task[None] | None = None
        self._active_proc: asyncio.subprocess.Process | None = None
        self._active_job_id: str | None = None
        self._cancelled_ids: set[str] = set()

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def shutdown(self) -> None:
        if self._active_job_id:
            await self.cancel_job(self._active_job_id)
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None

    def list_jobs(self) -> list[JobRecord]:
        return [self._jobs[jid] for jid in reversed(self._job_order) if jid in self._jobs]

    def get_job(self, job_id: str) -> JobRecord:
        if job_id not in self._jobs:
            raise KeyError(f"Job not found: {job_id}")
        return self._jobs[job_id]

    def active_job_lookup(self) -> dict[str, tuple[str, str, str | None]]:
        """Map `project_id -> (job_id, status, current_stage)` for queued/running jobs."""
        out: dict[str, tuple[str, str, str | None]] = {}
        for jid in self._job_order:
            job = self._jobs[jid]
            if job.status in {"queued", "running"}:
                out[job.project_id] = (job.job_id, job.status, job.current_stage)
        return out

    def latest_failed_stage(self, project_id: str) -> str | None:
        for jid in reversed(self._job_order):
            job = self._jobs[jid]
            if job.project_id == project_id:
                if job.status == "failed":
                    return job.current_stage
                if job.status in {"running", "completed"}:
                    return None
        return None

    def _broadcast(self, event: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(event)

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        try:
            yield {
                "type": "snapshot",
                "jobs": [j.model_dump() for j in self.list_jobs()[:20]],
            }
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield item
                except TimeoutError:
                    yield {"type": "heartbeat", "ts": _now_iso()}
        finally:
            self._subscribers.discard(q)

    def enqueue(
        self,
        project_id: str,
        *,
        kind: JobKind,
        params: dict[str, Any] | None = None,
    ) -> JobRecord:
        meta, _ = self.store.load_meta(project_id)
        job_id = uuid.uuid4().hex[:12]
        job = JobRecord(
            job_id=job_id,
            project_id=project_id,
            project_title=meta.title,
            kind=kind,
            status="queued",
            message="已加入本地任务队列…",
            created_at=_now_iso(),
            params=params or {},
        )
        self._jobs[job_id] = job
        self._job_order.append(job_id)
        self._queue.put_nowait(job_id)
        self._broadcast({"type": "job_update", "job": job.model_dump()})
        return job

    async def cancel_job(self, job_id: str) -> JobRecord:
        job = self.get_job(job_id)
        if job.status in {"completed", "failed", "cancelled"}:
            return job

        self._cancelled_ids.add(job_id)
        if job.status == "queued":
            job.status = "cancelled"
            job.message = "已从队列取消"
            job.finished_at = _now_iso()
            self._broadcast({"type": "job_update", "job": job.model_dump()})
            return job

        proc = self._active_proc
        if self._active_job_id == job_id and proc is not None and proc.returncode is None:
            job.message = "正在停止并释放本地内存…"
            self._broadcast({"type": "job_update", "job": job.model_dump()})
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.5)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                with contextlib.suppress(Exception):
                    await proc.wait()

        job.status = "cancelled"
        job.message = "任务已手动停止"
        job.finished_at = _now_iso()
        self._broadcast({"type": "job_update", "job": job.model_dump()})
        return job

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                if job_id in self._cancelled_ids:
                    continue
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue
                await self._run_single_job(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                job = self._jobs.get(job_id)
                if job is not None and job.status not in {"cancelled", "failed"}:
                    job.status = "failed"
                    job.error = str(exc)
                    job.message = f"调度异常：{exc}"
                    job.finished_at = _now_iso()
                    self._broadcast({"type": "job_update", "job": job.model_dump()})
            finally:
                self._queue.task_done()

    def _append_log(self, job: JobRecord, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        job.logs.append(clean)
        if len(job.logs) > _MAX_LOG_LINES:
            del job.logs[: len(job.logs) - _MAX_LOG_LINES]

    def _handle_worker_event(self, job: JobRecord, payload: dict[str, Any]) -> None:
        ev_type = str(payload.get("type", ""))
        stage = payload.get("stage")
        msg = payload.get("message")
        if isinstance(stage, str):
            job.current_stage = stage
        if isinstance(msg, str) and msg:
            job.message = msg
            self._append_log(job, f"[{stage or job.kind}] {msg}")

        if ev_type == "stage_started" and isinstance(stage, str):
            idx = _STAGE_INDEX.get(stage, 0)
            job.progress = round(min(0.95, idx / max(1, len(STAGE_DEFS))), 3)
        elif ev_type == "stage_progress":
            cur = float(payload.get("current") or 0)
            tot = float(payload.get("total") or 1)
            if job.kind == "redub_segments":
                job.progress = round(min(0.95, cur / max(1.0, tot)), 3)
            elif isinstance(stage, str) and stage in _STAGE_INDEX:
                base = _STAGE_INDEX[stage] / len(STAGE_DEFS)
                span = 1.0 / len(STAGE_DEFS)
                job.progress = round(min(0.98, base + span * (cur / max(1.0, tot))), 3)
        elif ev_type == "stage_completed" and isinstance(stage, str):
            idx = _STAGE_INDEX.get(stage, 0) + 1
            job.progress = round(min(0.98, idx / max(1, len(STAGE_DEFS))), 3)
            cleaned_dub = payload.get("cleaned_dub_segments")
            cleaned_set = set(cleaned_dub) if isinstance(cleaned_dub, list) else None
            with contextlib.suppress(Exception):
                self.store.mark_stages_clean(
                    job.project_id,
                    {stage},
                    cleaned_dub_segments=cleaned_set,
                )
            self._broadcast(
                {
                    "type": "project_updated",
                    "project_id": job.project_id,
                    "stage": stage,
                }
            )
        elif ev_type == "fetch_completed":
            local_src = payload.get("local_source_path")
            if isinstance(local_src, str) and local_src:
                with contextlib.suppress(Exception):
                    self.store.mark_stages_clean(
                        job.project_id,
                        set(),
                        local_source_path=local_src,
                    )
        elif ev_type == "job_failed":
            err = payload.get("error")
            if isinstance(err, str):
                job.error = err

        self._broadcast({"type": "job_update", "job": job.model_dump()})

    async def _run_single_job(self, job: JobRecord) -> None:
        meta, pdir = self.store.load_meta(job.project_id)
        job.status = "running"
        job.started_at = _now_iso()
        job.message = "正在启动本地处理引擎…"
        self._active_job_id = job.job_id
        self._broadcast({"type": "job_update", "job": job.model_dump()})

        spec = {
            "job_id": job.job_id,
            "kind": job.kind,
            "project_id": job.project_id,
            "project_dir": str(pdir),
            "meta": meta.model_dump(),
            "params": job.params,
        }
        tmp_spec = Path(tempfile.mkstemp(prefix="ovd_job_", suffix=".json")[1])
        tmp_spec.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

        try:
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "open_vivid_dub.server.worker_entry",
                str(tmp_spec),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            self._active_proc = proc

            assert proc.stdout is not None
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith(EVENT_PREFIX):
                    raw_json = line[len(EVENT_PREFIX) :]
                    try:
                        payload = json.loads(raw_json)
                        if isinstance(payload, dict):
                            self._handle_worker_event(job, payload)
                            continue
                    except json.JSONDecodeError:
                        pass
                self._append_log(job, line)
                self._broadcast(
                    {
                        "type": "job_log",
                        "job_id": job.job_id,
                        "project_id": job.project_id,
                        "line": line,
                    }
                )

            rc = await proc.wait()
            if job.job_id in self._cancelled_ids or job.status == "cancelled":
                job.status = "cancelled"
                job.message = "任务已取消"
            elif rc == 0:
                job.status = "completed"
                job.progress = 1.0
                if not job.message or job.message.endswith("…"):
                    job.message = "任务执行完成"
            else:
                job.status = "failed"
                if not job.error:
                    tail = job.logs[-1] if job.logs else f"Worker exited with code {rc}"
                    job.error = tail
                job.message = f"执行失败：{job.error}"
            job.finished_at = _now_iso()
            self._broadcast({"type": "job_update", "job": job.model_dump()})
            self._broadcast({"type": "project_updated", "project_id": job.project_id})
        finally:
            self._active_proc = None
            self._active_job_id = None
            with contextlib.suppress(OSError):
                tmp_spec.unlink()
