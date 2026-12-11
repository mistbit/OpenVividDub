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
        assert projects[0]["source_lang"] == "zh"
        assert projects[0]["target_lang"] == "en"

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


def test_server_project_config_defaults_and_rerender_subtitle_modes(tmp_path: Path) -> None:
    _seed_review_project(tmp_path, "sub_mode_proj")
    app = create_app(work_dir=tmp_path, serve_static=False)

    with TestClient(app) as client:
        # New project defaults to external subtitles and respects explicit config overrides
        src = create_synthetic_video(
            tmp_path / "clean.mp4", width=320, height=180, duration_sec=1.0
        )
        created = client.post(
            "/api/projects",
            json={
                "title": "Custom Config Project",
                "source_type": "local",
                "source_uri": str(src),
                "auto_start": False,
                "config": {
                    "solution": "full",
                    "source_lang": "en-US",
                    "target_lang": "zh-CN",
                    "erase_hardsubs": False,
                    "diarize": False,
                },
            },
        )
        assert created.status_code == 200
        cdata = created.json()
        assert cdata["config"]["burn_subtitles"] is False
        assert cdata["config"]["erase_hardsubs"] is False
        assert cdata["config"]["diarize"] is False
        assert cdata["config"]["source_lang"] == "en"
        assert cdata["config"]["target_lang"] == "zh"

        rejected = client.post(
            "/api/projects",
            json={
                "title": "Unsupported Lang",
                "source_type": "local",
                "source_uri": str(src),
                "auto_start": False,
                "config": {"solution": "full", "source_lang": "zh", "target_lang": "ja"},
            },
        )
        assert rejected.status_code == 422
        stage_map = {s["stage_id"]: s["status"] for s in cdata["stages"]}
        assert stage_map["07a_detect_subs"] == "skipped"
        assert stage_map["07b_erase"] == "skipped"

        # Seeded project rerender with default external subtitles (burn_subtitles=False)
        rev0 = client.get("/api/projects/sub_mode_proj/review").json()
        assert rev0["burn_subtitles"] is False
        assert rev0["rendered_burn_subtitles"] is None

        job_ext = client.post("/api/projects/sub_mode_proj/jobs", json={"kind": "rerender"})
        assert job_ext.status_code == 200
        jid = job_ext.json()["job_id"]
        deadline = time.time() + 25.0
        final_job = None
        while time.time() < deadline:
            jr = client.get(f"/api/jobs/{jid}").json()
            if jr["status"] in {"completed", "failed", "cancelled"}:
                final_job = jr
                break
            time.sleep(0.2)
        assert final_job is not None and final_job["status"] == "completed", final_job

        rev1 = client.get("/api/projects/sub_mode_proj/review").json()
        assert rev1["has_render"] is True
        assert rev1["burn_subtitles"] is False
        assert rev1["rendered_burn_subtitles"] is False
        assert rev1["media_tracks"]["srt_path"] is not None
        assert Path(rev1["media_tracks"]["srt_path"]).is_file()

        # Switch to burned subtitles and rerender
        patched = client.patch(
            "/api/projects/sub_mode_proj/render-settings",
            json={"burn_subtitles": True, "box_backdrop": True},
        )
        assert patched.status_code == 200
        assert patched.json()["burn_subtitles"] is True
        assert patched.json()["rendered_burn_subtitles"] is False

        job_burn = client.post("/api/projects/sub_mode_proj/jobs", json={"kind": "rerender"})
        assert job_burn.status_code == 200
        jid2 = job_burn.json()["job_id"]
        deadline = time.time() + 25.0
        final_job2 = None
        while time.time() < deadline:
            jr = client.get(f"/api/jobs/{jid2}").json()
            if jr["status"] in {"completed", "failed", "cancelled"}:
                final_job2 = jr
                break
            time.sleep(0.2)
        assert final_job2 is not None and final_job2["status"] == "completed", final_job2

        rev2 = client.get("/api/projects/sub_mode_proj/review").json()
        assert rev2["burn_subtitles"] is True
        assert rev2["rendered_burn_subtitles"] is True


def test_studio_watermark_config_enables_erase_stages_even_in_dub_mode(tmp_path: Path) -> None:
    work = tmp_path / "work"
    sample = tmp_path / "sample.mp4"
    sample.write_bytes(b"fake")

    app = create_app(work_dir=work, serve_static=False)
    with TestClient(app) as client:
        # 1. Default dub mode (erase_watermark=False) skips 07a / 07b
        c_off = client.post(
            "/api/projects",
            json={
                "title": "Dub No Watermark",
                "source_type": "local",
                "source_uri": str(sample),
                "auto_start": False,
                "config": {"solution": "dub", "erase_hardsubs": False},
            },
        )
        assert c_off.status_code == 200
        d_off = c_off.json()
        assert d_off["config"]["erase_watermark"] is False
        st_off = {s["stage_id"]: s["status"] for s in d_off["stages"]}
        assert st_off["07a_detect_subs"] == "skipped"
        assert st_off["07b_erase"] == "skipped"

        # 2. Dub mode WITH erase_watermark=True + dedicated watermark_provider activates 07a / 07b
        c_on = client.post(
            "/api/projects",
            json={
                "title": "Dub With Bilibili Watermark",
                "source_type": "local",
                "source_uri": str(sample),
                "auto_start": False,
                "config": {
                    "solution": "dub",
                    "erase_hardsubs": False,
                    "erase_watermark": True,
                    "watermark_provider": "lama_mps",
                    "watermark_box": "1550,40,1900,100",
                },
            },
        )
        assert c_on.status_code == 200
        d_on = c_on.json()
        assert d_on["config"]["erase_watermark"] is True
        assert d_on["config"]["watermark_provider"] == "lama_mps"
        assert d_on["config"]["watermark_box"] == "1550,40,1900,100"
        st_on = {s["stage_id"]: s["status"] for s in d_on["stages"]}
        assert st_on["07a_detect_subs"] == "pending"
        assert st_on["07b_erase"] == "pending"


def test_server_infers_en_to_zh_from_english_transcript(tmp_path: Path) -> None:
    pdir = tmp_path / "english_talk_cli"
    tr_dir = pdir / "03_transcribe"
    tr_dir.mkdir(parents=True, exist_ok=True)
    tr_doc = TranscriptDoc(
        provider="qwen3_asr",
        source_audio_path=str(pdir / "vocals.wav"),
        language="en",
        duration_sec=2.0,
        segments=[
            Segment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=2.0,
                text="Welcome to the OpenVividDub overview.",
                speaker_id="SPEAKER_00",
            )
        ],
        speaker_refs=[],
        elapsed_sec=0.1,
    )
    (tr_dir / "transcript.json").write_text(tr_doc.model_dump_json(indent=2), encoding="utf-8")

    app = create_app(work_dir=tmp_path, serve_static=False)
    with TestClient(app) as client:
        listed = client.get("/api/projects")
        assert listed.status_code == 200
        items = listed.json()
        assert len(items) == 1
        assert items[0]["source_lang"] == "en"
        assert items[0]["target_lang"] == "zh"
