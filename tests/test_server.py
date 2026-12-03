"""Integration tests for FastAPI Studio server, ProjectStore, HTTP Range, and worker jobs."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.schemas import (
    Segment,
    TranscriptDoc,
    TranslatedDoc,
    TranslatedSegment,
)
from open_vivid_dub.server.app import create_app


def _seed_review_project(work_dir: Path, name: str = "demo_proj") -> Path:
    pdir = work_dir / name
    (pdir / "01_ingest").mkdir(parents=True, exist_ok=True)
    src_video = create_synthetic_video(pdir / "input.mp4", width=640, height=360, duration_sec=2.0)

    # Run real ingest so 01_ingest files & audio tracks exist
    from open_vivid_dub.atoms.ingest import ingest

    ingest(src_video, pdir / "01_ingest")

    tr_dir = pdir / "03_transcribe"
    tr_dir.mkdir(parents=True, exist_ok=True)
    tr_doc = TranscriptDoc(
        provider="fake_asr",
        source_audio_path=str(pdir / "01_ingest" / "source_audio_48k.wav"),
        language="zh",
        duration_sec=2.0,
        segments=[
            Segment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=1.0,
                text="欢迎来到科普频道。",
                speaker_id="SPEAKER_00",
            ),
            Segment(
                segment_id="seg_0002",
                start_sec=1.0,
                end_sec=2.0,
                text="今天测试享界V8。",
                speaker_id="SPEAKER_00",
            ),
        ],
        speaker_refs=[],
        elapsed_sec=0.2,
    )
    (tr_dir / "transcript.json").write_text(tr_doc.model_dump_json(indent=2), encoding="utf-8")

    tl_dir = pdir / "04_translate"
    tl_dir.mkdir(parents=True, exist_ok=True)
    tl_doc = TranslatedDoc(
        provider="fake_llm",
        model="fake-chat",
        source_lang="zh",
        target_lang="en",
        glossary={"享界V8": "Stelato V8"},
        segments=[
            TranslatedSegment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=1.0,
                speaker_id="SPEAKER_00",
                source_text="欢迎来到科普频道。",
                translated_text="Welcome to the science channel.",
                target_duration_sec=1.0,
                estimated_speed_ratio=1.02,
            ),
            TranslatedSegment(
                segment_id="seg_0002",
                start_sec=1.0,
                end_sec=2.0,
                speaker_id="SPEAKER_00",
                source_text="今天测试享界V8。",
                translated_text="Today we test Luxeed V8.",
                target_duration_sec=1.0,
                estimated_speed_ratio=1.35,
            ),
        ],
        elapsed_sec=0.3,
        estimated_cost_cny=0.0012,
    )
    (tl_dir / "translation_en.json").write_text(tl_doc.model_dump_json(indent=2), encoding="utf-8")
    return pdir


def test_server_discovers_cli_project_review_edit_and_range_media(tmp_path: Path) -> None:
    _seed_review_project(tmp_path, "sample_cli")
    app = create_app(work_dir=tmp_path, serve_static=False)

    with TestClient(app) as client:
        info = client.get("/api/system/info")
        assert info.status_code == 200
        info_data = info.json()
        assert info_data["ffmpeg_ready"] is True
        dub_opts = info_data["dub_providers"]
        assert [o["id"] for o in dub_opts] == ["qwen3_mlx", "qwen3_mlx_icl"]
        assert dub_opts[0]["recommended"] is True
        assert dub_opts[1]["requires_clean_vocals"] is True

        listed = client.get("/api/projects")
        assert listed.status_code == 200
        projects = listed.json()
        assert len(projects) == 1
        pid = projects[0]["project_id"]
        assert pid == "sample_cli"

        # Review payload merges transcript + translation + glossary
        rev = client.get(f"/api/projects/{pid}/review")
        assert rev.status_code == 200
        data = rev.json()
        assert len(data["segments"]) == 2
        assert data["glossary"]["享界V8"] == "Stelato V8"

        # Edit segment text -> persists JSON and marks dirty for redub
        patched = client.patch(
            f"/api/projects/{pid}/segments",
            json={
                "segments": [
                    {
                        "segment_id": "seg_0002",
                        "translated_text": "Today we test Stelato V8.",
                    }
                ]
            },
        )
        assert patched.status_code == 200
        p_data = patched.json()
        assert p_data["segments"][1]["translated_text"] == "Today we test Stelato V8."
        assert "seg_0002" in p_data["dirty_dub_segment_ids"]

        # Speaker rename & glossary update & render settings
        sp = client.patch(
            f"/api/projects/{pid}/speakers",
            json={"speaker_names": {"SPEAKER_00": "主讲人"}},
        )
        assert sp.status_code == 200
        assert sp.json()["speakers"][0]["display_name"] == "主讲人"

        rs = client.patch(
            f"/api/projects/{pid}/render-settings",
            json={"bilingual": True, "box_backdrop": True, "video_bitrate": "2200k"},
        )
        assert rs.status_code == 200
        assert rs.json()["bilingual"] is True
        assert rs.json()["box_backdrop"] is True
        assert rs.json()["video_bitrate"] == "2200k"

        # HTTP Range 206 media streaming on source video
        r_partial = client.get(
            f"/api/projects/{pid}/media/source_video",
            headers={"Range": "bytes=0-1023"},
        )
        assert r_partial.status_code == 206
        assert r_partial.headers["accept-ranges"] == "bytes"
        assert r_partial.headers["content-range"].startswith("bytes 0-1023/")
        assert len(r_partial.content) == 1024


def test_server_create_project_and_worker_subprocess_execution(tmp_path: Path) -> None:
    src = create_synthetic_video(tmp_path / "raw_clip.mp4", width=320, height=180, duration_sec=1.2)
    work_dir = tmp_path / "work"
    app = create_app(work_dir=work_dir, serve_static=False)

    with TestClient(app) as client:
        resp = client.post(
            "/api/projects",
            json={
                "title": "Subprocess Smoke",
                "source_type": "local",
                "source_uri": str(src),
                "auto_start": False,
                "config": {
                    "solution": "full",
                    "skip_separate": True,
                    "pause_after_translate": True,
                },
            },
        )
        assert resp.status_code == 200
        pid = resp.json()["project_id"]

        # Trigger real isolated subprocess job stopping after 02_separate (fast offline)
        job_resp = client.post(
            f"/api/projects/{pid}/jobs",
            json={"kind": "run_pipeline", "resume": True, "stop_after": "02_separate"},
        )
        assert job_resp.status_code == 200
        job_id = job_resp.json()["job_id"]

        # Poll until worker subprocess completes
        deadline = time.time() + 20.0
        final_job = None
        while time.time() < deadline:
            jr = client.get(f"/api/jobs/{job_id}").json()
            if jr["status"] in {"completed", "failed", "cancelled"}:
                final_job = jr
                break
            time.sleep(0.2)

        assert final_job is not None
        assert final_job["status"] == "completed", final_job
        detail = client.get(f"/api/projects/{pid}").json()
        stage_map = {s["stage_id"]: s["status"] for s in detail["stages"]}
        assert stage_map["01_ingest"] == "completed"
        assert stage_map["02_separate"] == "skipped"
        assert detail["media_tracks"]["source_video"] is not None
        assert detail["media_tracks"]["vocals"] is not None
