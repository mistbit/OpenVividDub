"""Isolated subprocess worker entry point for OpenVividDub Studio jobs.

Running heavy MLX / PyTorch / FFmpeg atoms in a dedicated short-lived child process ensures:
1. Complete unified memory release on Apple Silicon (16GB) when each job finishes.
2. Clean, immediate job cancellation via process-group signal termination.
3. Zero blocking of the FastAPI event loop or HTTP Range media streaming.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from open_vivid_dub.atoms.dub import dub
from open_vivid_dub.atoms.fetch import download_video
from open_vivid_dub.atoms.mix import mix
from open_vivid_dub.atoms.render import render
from open_vivid_dub.atoms.translate import translate
from open_vivid_dub.pipeline import (
    PipelineResult,
    _try_load_dub,
    _try_load_erase,
    _try_load_ingest,
    _try_load_mix,
    _try_load_separate,
    _try_load_transcript,
    _try_load_translation,
    run_pipeline,
)
from open_vivid_dub.server.models import ProjectMeta

EVENT_PREFIX = "@@OVD_EVENT@@"


def emit(payload: dict[str, Any]) -> None:
    print(f"{EVENT_PREFIX}{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _clear_stage_manifest(pdir: Path, stage_id: str, target_lang: str) -> None:
    mapping: dict[str, list[Path]] = {
        "01_ingest": [pdir / "01_ingest" / "ingest_result.json"],
        "02_separate": [pdir / "02_separate" / "separate_result.json"],
        "03_transcribe": [pdir / "03_transcribe" / "transcript.json"],
        "04_translate": [pdir / "04_translate" / f"translation_{target_lang}.json"],
        "05_dub": [pdir / "05_dub" / "dub_manifest.json"],
        "06_mix": [pdir / "06_mix" / "mix_result.json"],
        "07a_detect_subs": [pdir / "07_erase" / "subtitle_masks.json"],
        "07b_erase": [pdir / "07_erase" / "erase_result.json"],
        "08_render": [pdir / "08_render" / "render_result.json"],
    }
    for path in mapping.get(stage_id, []):
        if path.is_file():
            path.unlink()


def _write_pipeline_summary_if_complete(
    meta: ProjectMeta, pdir: Path, render_video: str, srt: str | None, ass: str | None
) -> None:
    pipe_path = pdir / "pipeline_result.json"
    existing = None
    if pipe_path.is_file():
        try:
            existing = PipelineResult.model_validate_json(pipe_path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
    res = PipelineResult(
        solution=meta.config.solution,
        source_uri=meta.source_uri,
        output_dir=str(pdir),
        final_video_path=render_video,
        srt_path=srt,
        ass_path=ass,
        steps_executed=existing.steps_executed if existing else ["08_render"],
        total_elapsed_sec=existing.total_elapsed_sec if existing else 0.0,
        estimated_cost_cny=existing.estimated_cost_cny if existing else 0.0,
    )
    pipe_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")


def _run_mix_stage(meta: ProjectMeta, pdir: Path) -> Any:
    ingest_res = _try_load_ingest(pdir)
    sep_res = _try_load_separate(pdir)
    tl_doc = _try_load_translation(pdir, meta.config.target_lang)
    dub_doc = _try_load_dub(pdir)
    if dub_doc is None:
        raise RuntimeError("未找到 05_dub 配音结果，无法执行混音。")
    emit(
        {
            "type": "stage_started",
            "stage": "06_mix",
            "message": "正在借位对齐、保共振峰变速与响度混音…",
        }
    )
    mix_res = mix(
        dub_doc,
        pdir / "06_mix",
        bgm_path=Path(sep_res.bgm_path) if sep_res else None,
        translated=tl_doc,
        total_duration_sec=ingest_res.media_info.duration_sec if ingest_res else None,
    )
    emit(
        {
            "type": "stage_completed",
            "stage": "06_mix",
            "elapsed_sec": mix_res.elapsed_sec,
            "message": (
                f"混音完成 ({mix_res.integrated_lufs} LUFS, "
                f"max {mix_res.max_speed_ratio:.2f}x)"
            ),
        }
    )
    return mix_res


def _run_render_stage(meta: ProjectMeta, pdir: Path) -> Any:
    cfg = meta.config
    ingest_res = _try_load_ingest(pdir)
    erase_res = _try_load_erase(pdir)
    mix_res = _try_load_mix(pdir)
    tl_doc = _try_load_translation(pdir, cfg.target_lang)

    if erase_res is not None and Path(erase_res.clean_video_path).is_file():
        video_in = Path(erase_res.clean_video_path)
    elif ingest_res is not None and Path(ingest_res.video_path).is_file():
        video_in = Path(ingest_res.video_path)
    elif meta.local_source_path and Path(meta.local_source_path).is_file():
        video_in = Path(meta.local_source_path)
    else:
        raise RuntimeError("未找到可用于渲染的视频文件。")

    audio_in = (
        Path(mix_res.dubbed_audio_path)
        if cfg.solution in {"full", "dub"} and mix_res is not None
        else None
    )
    aligned_in: Path | Any = (
        Path(mix_res.aligned_doc_path)
        if mix_res is not None and Path(mix_res.aligned_doc_path).is_file()
        else tl_doc
    )

    burn_subs = bool(cfg.burn_subtitles)
    style = cfg.subtitle_style.model_copy(update={"bilingual": cfg.bilingual})
    emit(
        {
            "type": "stage_started",
            "stage": "08_render",
            "message": (
                "正在排版字幕并烧录压制成片…" if burn_subs else "正在生成外挂字幕并封装成片…"
            ),
        }
    )
    src_vbitrate = (
        ingest_res.media_info.video.bitrate_bps
        if ingest_res is not None and ingest_res.media_info.video is not None
        else None
    )
    render_res = render(
        video_in,
        pdir / "08_render",
        audio_path=audio_in,
        aligned_doc=aligned_in,
        style=style,
        burn_subtitles=burn_subs,
        box_backdrop=cfg.box_backdrop,
        video_bitrate=cfg.video_bitrate,
        source_bitrate_bps=src_vbitrate,
    )
    _write_pipeline_summary_if_complete(
        meta, pdir, render_res.output_video_path, render_res.srt_path, render_res.ass_path
    )
    emit(
        {
            "type": "stage_completed",
            "stage": "08_render",
            "elapsed_sec": render_res.elapsed_sec,
            "message": f"成片渲染完成 ({render_res.width}×{render_res.height})",
        }
    )
    return render_res


def execute_job(spec: dict[str, Any]) -> None:
    kind: str = spec["kind"]
    pdir = Path(spec["project_dir"]).resolve()
    meta = ProjectMeta.model_validate(spec["meta"])
    params: dict[str, Any] = spec.get("params") or {}
    cfg = meta.config

    emit({"type": "job_started", "kind": kind, "message": "Worker 进程已启动"})

    if kind in {"fetch_and_run", "run_pipeline"}:
        source_for_pipeline: str | Path = meta.local_source_path or meta.source_uri

        if kind == "fetch_and_run" and not (
            meta.local_source_path and Path(meta.local_source_path).is_file()
        ):
            emit(
                {
                    "type": "stage_started",
                    "stage": "01_ingest",
                    "message": "正在下载远程视频与封面…",
                }
            )
            fetch_res = download_video(
                meta.source_uri,
                pdir / "00_fetch",
                quality=cfg.fetch_quality,
                codec=cfg.fetch_codec,
                part=cfg.fetch_part,
                download_cover=True,
                cookies_from_browser=cfg.fetch_cookies_from_browser,
                cookie_string=cfg.fetch_cookie,
                filename_stem="source",
            )
            source_for_pipeline = Path(fetch_res.output_path)
            emit(
                {
                    "type": "fetch_completed",
                    "local_source_path": str(source_for_pipeline),
                    "message": f"视频下载完成：{fetch_res.selected_quality_label or 'MP4'}",
                }
            )

        for st in params.get("force_stages") or []:
            _clear_stage_manifest(pdir, str(st), cfg.target_lang)

        stop_after = params.get("stop_after")
        run_pipeline(
            source_for_pipeline,
            pdir,
            solution=cfg.solution,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
            category=cfg.category,
            glossary=cfg.glossary or None,
            diarize=cfg.diarize,
            bilingual=cfg.bilingual,
            box_backdrop=cfg.box_backdrop,
            burn_subtitles=cfg.burn_subtitles,
            erase_hardsubs=cfg.erase_hardsubs,
            erase_watermark=cfg.erase_watermark or bool(cfg.watermark_box),
            watermark_provider=cfg.watermark_provider,
            watermark_box=cfg.watermark_box,
            skip_separate=cfg.skip_separate,
            resume=bool(params.get("resume", True)),
            stop_after=stop_after,
            video_bitrate=cfg.video_bitrate,
            subtitle_style=cfg.subtitle_style,
            separator_provider=cfg.separator_provider,
            asr_provider=cfg.asr_provider,
            translate_provider=cfg.translate_provider,
            translate_model=cfg.translate_model,
            dub_provider=cfg.dub_provider,
            detect_provider=cfg.detect_provider,
            erase_provider=cfg.erase_provider,
            erase_mode=cfg.erase_mode,
            progress_callback=emit,
        )

    elif kind == "retranslate":
        tr_doc = _try_load_transcript(pdir)
        if tr_doc is None:
            raise RuntimeError("未找到 03_transcribe 转写结果，请先运行转写。")
        emit(
            {
                "type": "stage_started",
                "stage": "04_translate",
                "message": "正在使用最新术语表与原文重新翻译…",
            }
        )
        tl_doc = translate(
            tr_doc,
            pdir / "04_translate",
            provider=cfg.translate_provider,
            model=cfg.translate_model,
            target_lang=cfg.target_lang,
            glossary=cfg.glossary or None,
            category=cfg.category,
        )
        emit(
            {
                "type": "stage_completed",
                "stage": "04_translate",
                "elapsed_sec": tl_doc.elapsed_sec,
                "message": (
                    f"重新翻译完成：{len(tl_doc.segments)} 句 (¥{tl_doc.estimated_cost_cny:.4f})"
                ),
            }
        )

    elif kind == "redub_segments":
        tr_doc = _try_load_transcript(pdir)
        tl_doc = _try_load_translation(pdir, cfg.target_lang)
        if tr_doc is None or tl_doc is None:
            raise RuntimeError("缺少转写或翻译产物，无法局部重配音。")
        seg_ids = params.get("segment_ids")
        target_ids = list(seg_ids) if seg_ids else None
        count_desc = f"{len(target_ids)} 句" if target_ids else f"全部 {len(tl_doc.segments)} 句"
        emit(
            {
                "type": "stage_started",
                "stage": "05_dub",
                "message": f"正在加载音色克隆模型并重配 {count_desc}…",
            }
        )

        def _on_prog(cur: int, tot: int, sid: str) -> None:
            emit(
                {
                    "type": "stage_progress",
                    "stage": "05_dub",
                    "current": cur,
                    "total": tot,
                    "message": f"正在重配 {cur}/{tot} ({sid})",
                }
            )

        manifest = dub(
            tl_doc,
            tr_doc.speaker_refs,
            pdir / "05_dub",
            provider=cfg.dub_provider,
            segment_ids=target_ids,
            progress_callback=_on_prog,
        )
        emit(
            {
                "type": "stage_completed",
                "stage": "05_dub",
                "elapsed_sec": manifest.elapsed_sec,
                "cleaned_dub_segments": target_ids or [s.segment_id for s in manifest.segments],
                "message": f"局部配音完成 ({count_desc}, {manifest.elapsed_sec:.1f}s)",
            }
        )

        if params.get("auto_remix_render"):
            _run_mix_stage(meta, pdir)
            _run_render_stage(meta, pdir)

    elif kind == "remix_and_render":
        if cfg.solution in {"full", "dub"}:
            _run_mix_stage(meta, pdir)
        _run_render_stage(meta, pdir)

    elif kind == "rerender":
        _run_render_stage(meta, pdir)

    else:
        raise ValueError(f"Unknown job kind: {kind}")

    emit({"type": "job_completed", "message": "任务执行完成"})


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m open_vivid_dub.server.worker_entry <spec.json>", file=sys.stderr)
        return 2
    spec_path = Path(sys.argv[1])
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        execute_job(spec)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        emit({"type": "job_failed", "error": str(exc), "message": f"执行失败：{exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
