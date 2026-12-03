"""End-to-end 8-atom video localization pipeline supporting VividDub's 3 turnkey solutions."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from open_vivid_dub.atoms.dub import dub
from open_vivid_dub.atoms.erase import detect_subs, erase
from open_vivid_dub.atoms.ingest import ingest
from open_vivid_dub.atoms.mix import mix
from open_vivid_dub.atoms.render import render
from open_vivid_dub.atoms.separate import separate
from open_vivid_dub.atoms.transcribe import transcribe
from open_vivid_dub.atoms.translate import translate
from open_vivid_dub.schemas import (
    DubManifest,
    EraseResult,
    IngestResult,
    MixResult,
    RenderResult,
    SeparateResult,
    SubtitleMaskDoc,
    SubtitleStyle,
    TranscriptDoc,
    TranslatedDoc,
)

SolutionMode = Literal["full", "dub", "sub"]
StageId = Literal[
    "01_ingest",
    "02_separate",
    "03_transcribe",
    "04_translate",
    "05_dub",
    "06_mix",
    "07a_detect_subs",
    "07b_erase",
    "08_render",
]
StageState = Literal["pending", "running", "completed", "stale", "skipped", "failed"]
ProgressCallback = Callable[[dict[str, Any]], None]

STAGE_DEFS: tuple[tuple[StageId, str, Literal["setup", "audio", "video", "output"]], ...] = (
    ("01_ingest", "视频准备", "setup"),
    ("02_separate", "人声分离", "audio"),
    ("03_transcribe", "转写与分轨", "audio"),
    ("04_translate", "口语翻译", "audio"),
    ("05_dub", "音色克隆配音", "audio"),
    ("06_mix", "混音对齐", "audio"),
    ("07a_detect_subs", "硬字幕检测", "video"),
    ("07b_erase", "硬字幕擦除", "video"),
    ("08_render", "成片渲染", "output"),
)


class StageStatus(BaseModel):
    """Inspection status of one localization pipeline stage on disk."""

    stage_id: StageId
    label: str
    branch: Literal["setup", "audio", "video", "output"]
    status: StageState = "pending"
    elapsed_sec: float | None = None
    summary: str = ""
    artifact_paths: list[str] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Summary manifest of a full (or paused) `ovd run` localization execution."""

    schema_version: str = "1.0"
    solution: SolutionMode
    source_uri: str
    output_dir: str
    final_video_path: str
    srt_path: str | None = None
    ass_path: str | None = None
    steps_executed: list[str] = Field(default_factory=list)
    paused_after: str | None = None
    total_elapsed_sec: float = Field(ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)


def _emit(cb: ProgressCallback | None, payload: dict[str, Any]) -> None:
    if cb is None:
        return
    try:
        cb(payload)
    except Exception:
        pass


def _load_json_model[TModel: BaseModel](path: Path, model_cls: type[TModel]) -> TModel | None:
    if not path.is_file():
        return None
    try:
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _file_nonempty(path_str: str | None) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    return p.is_file() and p.stat().st_size > 0


def _try_load_ingest(out: Path) -> IngestResult | None:
    res = _load_json_model(out / "01_ingest" / "ingest_result.json", IngestResult)
    if (
        res is not None
        and _file_nonempty(res.video_path)
        and _file_nonempty(res.audio_48k_path)
        and _file_nonempty(res.audio_16k_mono_path)
    ):
        return res
    return None


def _try_load_separate(out: Path) -> SeparateResult | None:
    res = _load_json_model(out / "02_separate" / "separate_result.json", SeparateResult)
    if res is not None and _file_nonempty(res.vocals_path) and _file_nonempty(res.bgm_path):
        return res
    return None


def _try_load_transcript(out: Path) -> TranscriptDoc | None:
    doc = _load_json_model(out / "03_transcribe" / "transcript.json", TranscriptDoc)
    if doc is not None and len(doc.segments) > 0:
        return doc
    return None


def _try_load_translation(out: Path, target_lang: str) -> TranslatedDoc | None:
    tdir = out / "04_translate"
    doc = _load_json_model(tdir / f"translation_{target_lang}.json", TranslatedDoc)
    if doc is not None and len(doc.segments) > 0:
        return doc
    if tdir.is_dir():
        for cand in sorted(tdir.glob("translation_*.json")):
            doc = _load_json_model(cand, TranslatedDoc)
            if doc is not None and len(doc.segments) > 0:
                return doc
    return None


def _try_load_dub(out: Path) -> DubManifest | None:
    doc = _load_json_model(out / "05_dub" / "dub_manifest.json", DubManifest)
    if doc is not None and len(doc.segments) > 0:
        if all(_file_nonempty(s.audio_path) for s in doc.segments):
            return doc
    return None


def _try_load_mix(out: Path) -> MixResult | None:
    res = _load_json_model(out / "06_mix" / "mix_result.json", MixResult)
    if (
        res is not None
        and _file_nonempty(res.dubbed_audio_path)
        and _file_nonempty(res.aligned_doc_path)
    ):
        return res
    return None


def _try_load_masks(out: Path) -> SubtitleMaskDoc | None:
    return _load_json_model(out / "07_erase" / "subtitle_masks.json", SubtitleMaskDoc)


def _try_load_erase(out: Path) -> EraseResult | None:
    res = _load_json_model(out / "07_erase" / "erase_result.json", EraseResult)
    if res is not None and _file_nonempty(res.clean_video_path):
        return res
    return None


def _try_load_render(out: Path) -> RenderResult | None:
    res = _load_json_model(out / "08_render" / "render_result.json", RenderResult)
    if res is not None and _file_nonempty(res.output_video_path):
        return res
    return None


def inspect_pipeline_stages(
    output_dir: Path,
    *,
    solution: SolutionMode = "full",
    target_lang: str = "en",
    skip_separate: bool = False,
    erase_hardsubs: bool | None = None,
    erase_watermark: bool = False,
    stale_stages: set[str] | None = None,
    running_stage: str | None = None,
    failed_stage: str | None = None,
) -> list[StageStatus]:
    """Inspect existing stage artifacts under `output_dir` for UI display and `--resume`."""
    out = output_dir.resolve()
    stale = stale_stages or set()
    do_dub = solution in {"full", "dub"}
    do_erase_subs = erase_hardsubs if erase_hardsubs is not None else (solution in {"full", "sub"})
    do_erase_any = do_erase_subs or erase_watermark

    ingest_res = _try_load_ingest(out)
    sep_res = _try_load_separate(out)
    tr_doc = _try_load_transcript(out)
    tl_doc = _try_load_translation(out, target_lang)
    dub_doc = _try_load_dub(out)
    mix_res = _try_load_mix(out)
    mask_doc = _try_load_masks(out)
    erase_res = _try_load_erase(out)
    render_res = _try_load_render(out)

    results: list[StageStatus] = []
    for stage_id, label, branch in STAGE_DEFS:
        status: StageState = "pending"
        elapsed: float | None = None
        summary = ""
        artifacts: list[str] = []

        if stage_id == "01_ingest":
            if ingest_res is not None:
                status = "completed"
                elapsed = ingest_res.elapsed_sec
                v = ingest_res.media_info.video
                res_str = f"{v.width}×{v.height}" if v else "仅音频"
                summary = f"{res_str} · {ingest_res.media_info.duration_sec:.1f}s"
                artifacts = [ingest_res.video_path, ingest_res.audio_48k_path]
        elif stage_id == "02_separate":
            if sep_res is not None:
                status = "skipped" if sep_res.provider == "bypass" else "completed"
                elapsed = sep_res.elapsed_sec
                summary = (
                    "已旁路（纯口播直通）"
                    if sep_res.provider == "bypass"
                    else f"{sep_res.provider}"
                )
                artifacts = [sep_res.vocals_path, sep_res.bgm_path]
            elif skip_separate:
                status = "skipped"
                summary = "已配置跳过人声分离"
        elif stage_id == "03_transcribe":
            if tr_doc is not None:
                status = "completed"
                elapsed = tr_doc.elapsed_sec
                summary = f"{len(tr_doc.segments)} 句 · {len(tr_doc.speaker_refs)} 位说话人"
                artifacts = [str(out / "03_transcribe" / "transcript.json")]
        elif stage_id == "04_translate":
            if tl_doc is not None:
                status = "completed"
                elapsed = tl_doc.elapsed_sec
                summary = (
                    f"{len(tl_doc.segments)} 句 · {tl_doc.source_lang}→{tl_doc.target_lang}"
                    f" · ¥{tl_doc.estimated_cost_cny:.4f}"
                )
                artifacts = [str(out / "04_translate" / f"translation_{tl_doc.target_lang}.json")]
        elif stage_id == "05_dub":
            if not do_dub:
                status = "skipped"
                summary = "当前方案无需配音"
            elif dub_doc is not None:
                status = "completed"
                elapsed = dub_doc.elapsed_sec
                summary = f"{len(dub_doc.segments)} 句已配音"
                artifacts = [str(out / "05_dub" / "dub_manifest.json")]
        elif stage_id == "06_mix":
            if not do_dub:
                status = "skipped"
                summary = "当前方案无需混音"
            elif mix_res is not None:
                status = "completed"
                elapsed = mix_res.elapsed_sec
                lufs = (
                    f"{mix_res.integrated_lufs:.1f} LUFS"
                    if mix_res.integrated_lufs is not None
                    else ""
                )
                summary = f"{lufs} · 最大变速 {mix_res.max_speed_ratio:.2f}x".strip(" ·")
                artifacts = [mix_res.dubbed_audio_path, mix_res.aligned_doc_path]
        elif stage_id == "07a_detect_subs":
            if not do_erase_any:
                status = "skipped"
                summary = "当前方案不擦除画面"
            elif mask_doc is not None:
                status = "completed"
                elapsed = mask_doc.elapsed_sec
                sub_cnt = sum(1 for e in mask_doc.events if e.category == "subtitle")
                wm_cnt = sum(1 for e in mask_doc.events if e.category == "watermark")
                prot_cnt = len(mask_doc.events) - sub_cnt - wm_cnt
                if do_erase_subs and erase_watermark:
                    wm_part = f" · {wm_cnt} 处水印" if wm_cnt else " · 无 B 站水印"
                    summary = f"检出 {sub_cnt} 条字幕{wm_part}"
                elif erase_watermark and not do_erase_subs:
                    summary = f"检出 {wm_cnt} 处 B 站水印" if wm_cnt else "未检出 B 站水印"
                else:
                    summary = f"检出 {sub_cnt} 条字幕 / {prot_cnt} 处保护区"
                artifacts = [str(out / "07_erase" / "subtitle_masks.json")]
        elif stage_id == "07b_erase":
            if not do_erase_any:
                status = "skipped"
                summary = "当前方案不擦除画面"
            elif erase_res is not None:
                status = "completed"
                elapsed = erase_res.elapsed_sec
                wm_tag = ""
                if erase_res.erased_watermarks > 0:
                    if (
                        erase_res.watermark_provider
                        and erase_res.watermark_provider != erase_res.provider
                    ):
                        wm_tag = f" · 水印({erase_res.watermark_provider})"
                    else:
                        wm_tag = " · 含水印"
                summary = f"{erase_res.provider} ({erase_res.mode}){wm_tag}"
                artifacts = [erase_res.clean_video_path]
            elif mask_doc is not None:
                has_sub_ev = do_erase_subs and any(
                    e.category == "subtitle" for e in mask_doc.events
                )
                has_wm_ev = erase_watermark and any(
                    e.category == "watermark" for e in mask_doc.events
                )
                if not has_sub_ev and not has_wm_ev:
                    status = "skipped"
                    if do_erase_subs and erase_watermark:
                        summary = "未检测到硬字幕或 B 站水印，自动跳过"
                    elif erase_watermark:
                        summary = "未检测到 B 站水印，自动跳过"
                    else:
                        summary = "未检测到硬字幕，自动跳过"
        elif stage_id == "08_render":
            if render_res is not None:
                status = "completed"
                elapsed = render_res.elapsed_sec
                sub_mode_tag = (
                    " · 硬字幕"
                    if render_res.burned_subtitles is True
                    else " · 外挂字幕"
                    if render_res.burned_subtitles is False
                    else ""
                )
                summary = (
                    f"{render_res.width}×{render_res.height} · "
                    f"{render_res.duration_sec:.1f}s{sub_mode_tag}"
                )
                cand_paths = (
                    render_res.output_video_path,
                    render_res.srt_path,
                    render_res.ass_path,
                )
                artifacts = [p for p in cand_paths if p]

        if stage_id in stale and status == "completed":
            status = "stale"
        if running_stage == stage_id:
            status = "running"
        elif failed_stage == stage_id:
            status = "failed"

        results.append(
            StageStatus(
                stage_id=stage_id,
                label=label,
                branch=branch,
                status=status,
                elapsed_sec=elapsed,
                summary=summary,
                artifact_paths=artifacts,
            )
        )
    return results


def run_pipeline(
    source: str | Path,
    output_dir: Path,
    *,
    solution: SolutionMode = "full",
    source_lang: str = "zh",
    target_lang: str = "en",
    category: Literal["knowledge", "drama", "mixed"] = "knowledge",
    glossary: dict[str, str] | None = None,
    diarize: bool = True,
    bilingual: bool = False,
    box_backdrop: bool = False,
    burn_subtitles: bool = False,
    erase_hardsubs: bool | None = None,
    erase_watermark: bool = False,
    watermark_provider: str | None = None,
    watermark_box: str | None = None,
    skip_separate: bool = False,
    resume: bool = False,
    stop_after: StageId | None = None,
    video_bitrate: str | None = None,
    subtitle_style: SubtitleStyle | None = None,
    separator_provider: str | None = None,
    asr_provider: str | None = None,
    translate_provider: str | None = None,
    translate_model: str | None = None,
    dub_provider: str | None = None,
    detect_provider: str | None = None,
    erase_provider: str | None = None,
    erase_mode: Literal["fast", "clean"] = "fast",
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Execute an end-to-end localization pipeline (`full`, `dub`, or `sub`) over all 8 atoms."""
    t0 = time.perf_counter()
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    steps: list[str] = []
    total_cost = 0.0

    def _finish_paused(paused_stage: str) -> PipelineResult:
        res = PipelineResult(
            solution=solution,
            source_uri=str(source),
            output_dir=str(out),
            final_video_path="",
            steps_executed=steps,
            paused_after=paused_stage,
            total_elapsed_sec=round(time.perf_counter() - t0, 3),
            estimated_cost_cny=round(total_cost, 4),
        )
        _emit(
            progress_callback,
            {
                "type": "pipeline_paused",
                "stage": paused_stage,
                "message": f"已在 {paused_stage} 完成后暂停，等待人工审校",
            },
        )
        return res

    # Step 01: Ingest
    ingest_res = _try_load_ingest(out) if resume else None
    if ingest_res is not None:
        _emit(
            progress_callback,
            {"type": "stage_cached", "stage": "01_ingest", "message": "复用已有视频准备产物"},
        )
    else:
        _emit(
            progress_callback,
            {"type": "stage_started", "stage": "01_ingest", "message": "正在解析视频并提取音轨…"},
        )
        ingest_res = ingest(source, out / "01_ingest")
        _emit(
            progress_callback,
            {
                "type": "stage_completed",
                "stage": "01_ingest",
                "elapsed_sec": ingest_res.elapsed_sec,
                "message": f"视频准备完成 ({ingest_res.media_info.duration_sec:.1f}s)",
            },
        )
    steps.append("01_ingest")
    if stop_after == "01_ingest":
        return _finish_paused("01_ingest")

    # Step 02: Separate vocals & BGM (or bypass for pure speech)
    sep_res = _try_load_separate(out) if resume else None
    if sep_res is not None and (not skip_separate or sep_res.provider == "bypass"):
        _emit(
            progress_callback,
            {"type": "stage_cached", "stage": "02_separate", "message": "复用已有分离音轨"},
        )
    else:
        _emit(
            progress_callback,
            {
                "type": "stage_started",
                "stage": "02_separate",
                "message": (
                    "跳过人声分离，正在直通干声…"
                    if skip_separate
                    else "正在分离人声与背景音 (RoFormer)…"
                ),
            },
        )
        sep_res = separate(
            Path(ingest_res.audio_48k_path),
            out / "02_separate",
            provider=separator_provider,
            skip=skip_separate,
        )
        _emit(
            progress_callback,
            {
                "type": "stage_completed",
                "stage": "02_separate",
                "elapsed_sec": sep_res.elapsed_sec,
                "message": (
                    "已旁路人声分离"
                    if sep_res.provider == "bypass"
                    else f"人声分离完成 ({sep_res.elapsed_sec:.1f}s)"
                ),
            },
        )
    steps.append("02_separate")
    if stop_after == "02_separate":
        return _finish_paused("02_separate")

    # Step 03: Transcribe + diarize + clean speaker reference extraction
    transcript_doc = _try_load_transcript(out) if resume else None
    if transcript_doc is not None:
        _emit(
            progress_callback,
            {"type": "stage_cached", "stage": "03_transcribe", "message": "复用已有转写与分轨结果"},
        )
    else:
        _emit(
            progress_callback,
            {
                "type": "stage_started",
                "stage": "03_transcribe",
                "message": "正在语音转写与多说话人声纹聚类…",
            },
        )
        transcript_doc = transcribe(
            Path(sep_res.vocals_path),
            out / "03_transcribe",
            provider=asr_provider,
            language=source_lang,
            diarize=diarize,
        )
        _emit(
            progress_callback,
            {
                "type": "stage_completed",
                "stage": "03_transcribe",
                "elapsed_sec": transcript_doc.elapsed_sec,
                "message": (
                    f"转写完成：{len(transcript_doc.segments)} 句，"
                    f"{len(transcript_doc.speaker_refs)} 位说话人"
                ),
            },
        )
    steps.append("03_transcribe")
    if stop_after == "03_transcribe":
        return _finish_paused("03_transcribe")

    # Step 04: Context- & duration-aware spoken dubbing translation
    translated_doc = _try_load_translation(out, target_lang) if resume else None
    if translated_doc is not None:
        _emit(
            progress_callback,
            {"type": "stage_cached", "stage": "04_translate", "message": "复用已有翻译结果"},
        )
    else:
        _emit(
            progress_callback,
            {
                "type": "stage_started",
                "stage": "04_translate",
                "message": "正在进行时长感知口语翻译…",
            },
        )
        translated_doc = translate(
            transcript_doc,
            out / "04_translate",
            provider=translate_provider,
            model=translate_model,
            target_lang=target_lang,
            glossary=glossary,
            category=category,
        )
        _emit(
            progress_callback,
            {
                "type": "stage_completed",
                "stage": "04_translate",
                "elapsed_sec": translated_doc.elapsed_sec,
                "message": (
                    f"翻译完成：{len(translated_doc.segments)} 句 "
                    f"(预估 ¥{translated_doc.estimated_cost_cny:.4f})"
                ),
            },
        )
    total_cost += translated_doc.estimated_cost_cny
    steps.append("04_translate")
    if stop_after == "04_translate":
        return _finish_paused("04_translate")

    # Steps 05 & 06: Voice-cloned dubbing + alignment/ducking/EBU R128 mastering
    dubbed_audio_path: Path | None = None
    aligned_for_render: Path | object = translated_doc
    if solution in {"full", "dub"}:
        dub_manifest = _try_load_dub(out) if resume else None
        if dub_manifest is not None:
            _emit(
                progress_callback,
                {"type": "stage_cached", "stage": "05_dub", "message": "复用已有配音音频"},
            )
        else:
            _emit(
                progress_callback,
                {
                    "type": "stage_started",
                    "stage": "05_dub",
                    "message": f"正在零样本音色克隆配音 ({len(translated_doc.segments)} 句)…",
                },
            )

            def _on_dub_prog(cur: int, tot: int, seg_id: str) -> None:
                _emit(
                    progress_callback,
                    {
                        "type": "stage_progress",
                        "stage": "05_dub",
                        "current": cur,
                        "total": tot,
                        "message": f"正在合成配音 {cur}/{tot} ({seg_id})",
                    },
                )

            dub_manifest = dub(
                translated_doc,
                transcript_doc.speaker_refs,
                out / "05_dub",
                provider=dub_provider,
                progress_callback=_on_dub_prog,
            )
            _emit(
                progress_callback,
                {
                    "type": "stage_completed",
                    "stage": "05_dub",
                    "elapsed_sec": dub_manifest.elapsed_sec,
                    "message": f"配音合成完成 ({len(dub_manifest.segments)} 句)",
                },
            )
        total_cost += dub_manifest.estimated_cost_cny
        steps.append("05_dub")
        if stop_after == "05_dub":
            return _finish_paused("05_dub")

        mix_res = _try_load_mix(out) if resume else None
        if mix_res is not None:
            _emit(
                progress_callback,
                {"type": "stage_cached", "stage": "06_mix", "message": "复用已有混音母带"},
            )
        else:
            _emit(
                progress_callback,
                {
                    "type": "stage_started",
                    "stage": "06_mix",
                    "message": "正在借位对齐、保共振峰变速与响度混音…",
                },
            )
            mix_res = mix(
                dub_manifest,
                out / "06_mix",
                bgm_path=Path(sep_res.bgm_path),
                translated=translated_doc,
                total_duration_sec=ingest_res.media_info.duration_sec,
            )
            _emit(
                progress_callback,
                {
                    "type": "stage_completed",
                    "stage": "06_mix",
                    "elapsed_sec": mix_res.elapsed_sec,
                    "message": (
                        f"混音完成 ({mix_res.integrated_lufs} LUFS, "
                        f"max {mix_res.max_speed_ratio:.2f}x)"
                    ),
                },
            )
        dubbed_audio_path = Path(mix_res.dubbed_audio_path)
        aligned_for_render = Path(mix_res.aligned_doc_path)
        steps.append("06_mix")
        if stop_after == "06_mix":
            return _finish_paused("06_mix")

    # Step 07: Hard-subtitle and/or Bilibili watermark detection + single-pass erasure
    video_for_render = Path(ingest_res.video_path)
    do_erase_subs = erase_hardsubs if erase_hardsubs is not None else (solution in {"full", "sub"})
    do_erase_any = do_erase_subs or erase_watermark
    if do_erase_any and ingest_res.media_info.video is not None:
        mask_doc = _try_load_masks(out) if resume else None
        if mask_doc is not None:
            if erase_watermark and not mask_doc.watermark_checked:
                mask_doc = None
            elif do_erase_subs and mask_doc.provider == "bilibili_watermark":
                mask_doc = None
        if mask_doc is not None:
            _emit(
                progress_callback,
                {
                    "type": "stage_cached",
                    "stage": "07a_detect_subs",
                    "message": "复用已有画面检测掩码",
                },
            )
        else:
            if do_erase_subs and erase_watermark:
                scan_msg = "正在扫描原视频硬字幕与 B 站水印…"
            elif erase_watermark:
                scan_msg = "正在精准检测 B 站官方水印…"
            else:
                scan_msg = "正在扫描原视频硬字幕区域…"
            _emit(
                progress_callback,
                {
                    "type": "stage_started",
                    "stage": "07a_detect_subs",
                    "message": scan_msg,
                },
            )
            mask_doc = detect_subs(
                video_for_render,
                out / "07_erase",
                provider=detect_provider,
                detect_subtitles=do_erase_subs,
                detect_watermark=erase_watermark,
                watermark_box=watermark_box,
            )
            sub_cnt = sum(1 for e in mask_doc.events if e.category == "subtitle")
            wm_cnt = sum(1 for e in mask_doc.events if e.category == "watermark")
            if do_erase_subs and erase_watermark:
                done_msg = f"画面检测完成：发现 {sub_cnt} 条字幕、{wm_cnt} 处水印"
            elif erase_watermark:
                done_msg = (
                    f"水印检测完成：发现 {wm_cnt} 处 B 站水印"
                    if wm_cnt
                    else "未检测到 B 站官方水印"
                )
            else:
                done_msg = f"字幕检测完成：发现 {sub_cnt} 条字幕事件"
            _emit(
                progress_callback,
                {
                    "type": "stage_completed",
                    "stage": "07a_detect_subs",
                    "elapsed_sec": mask_doc.elapsed_sec,
                    "message": done_msg,
                },
            )
        steps.append("07a_detect_subs")
        if stop_after == "07a_detect_subs":
            return _finish_paused("07a_detect_subs")

        has_sub_targets = do_erase_subs and any(e.category == "subtitle" for e in mask_doc.events)
        has_wm_targets = erase_watermark and any(e.category == "watermark" for e in mask_doc.events)
        if has_sub_targets or has_wm_targets:
            erase_res = _try_load_erase(out) if resume else None
            if erase_res is not None and has_wm_targets and erase_res.erased_watermarks == 0:
                erase_res = None
            if erase_res is not None:
                _emit(
                    progress_callback,
                    {"type": "stage_cached", "stage": "07b_erase", "message": "复用已有擦除后底片"},
                )
            else:
                if has_sub_targets and has_wm_targets:
                    erase_msg = "正在联合无痕擦除硬字幕与 B 站水印…"
                elif has_wm_targets:
                    erase_msg = "正在无痕擦除 B 站官方水印…"
                else:
                    erase_msg = "正在无痕擦除原始硬字幕…"
                _emit(
                    progress_callback,
                    {
                        "type": "stage_started",
                        "stage": "07b_erase",
                        "message": erase_msg,
                    },
                )
                # Filter events strictly to requested categories before erasure
                effective_events = [
                    e
                    for e in mask_doc.events
                    if (e.category != "subtitle" or do_erase_subs)
                    and (e.category != "watermark" or erase_watermark)
                ]
                eff_doc = mask_doc.model_copy(update={"events": effective_events})
                erase_res = erase(
                    video_for_render,
                    eff_doc,
                    out / "07_erase",
                    provider=erase_provider,
                    mode=erase_mode,
                    watermark_provider=watermark_provider,
                )
                _emit(
                    progress_callback,
                    {
                        "type": "stage_completed",
                        "stage": "07b_erase",
                        "elapsed_sec": erase_res.elapsed_sec,
                        "message": f"画面擦除完成 ({erase_res.elapsed_sec:.1f}s)",
                    },
                )
            total_cost += erase_res.estimated_cost_cny
            video_for_render = Path(erase_res.clean_video_path)
            steps.append("07b_erase")
        if stop_after == "07b_erase":
            return _finish_paused("07b_erase")

    # Step 08: Adaptive ASS/SRT generation + VideoToolbox/x264 final render (or lossless copy)
    burn_subs = bool(burn_subtitles)
    style = (
        subtitle_style.model_copy(update={"bilingual": bilingual})
        if subtitle_style is not None
        else SubtitleStyle(bilingual=bilingual)
    )
    _emit(
        progress_callback,
        {
            "type": "stage_started",
            "stage": "08_render",
            "message": (
                "正在排版字幕并烧录压制成片…" if burn_subs else "正在生成外挂字幕并封装成片…"
            ),
        },
    )
    src_vbitrate = ingest_res.media_info.video.bitrate_bps if ingest_res.media_info.video else None
    render_res: RenderResult = render(
        video_for_render,
        out / "08_render",
        audio_path=dubbed_audio_path,
        aligned_doc=aligned_for_render,  # type: ignore[arg-type]
        style=style,
        burn_subtitles=burn_subs,
        box_backdrop=box_backdrop,
        video_bitrate=video_bitrate,
        source_bitrate_bps=src_vbitrate,
    )
    _emit(
        progress_callback,
        {
            "type": "stage_completed",
            "stage": "08_render",
            "elapsed_sec": render_res.elapsed_sec,
            "message": f"成片渲染完成 ({render_res.width}×{render_res.height})",
        },
    )
    steps.append("08_render")

    pipe_res = PipelineResult(
        solution=solution,
        source_uri=str(source),
        output_dir=str(out),
        final_video_path=render_res.output_video_path,
        srt_path=render_res.srt_path,
        ass_path=render_res.ass_path,
        steps_executed=steps,
        total_elapsed_sec=round(time.perf_counter() - t0, 3),
        estimated_cost_cny=round(total_cost, 4),
    )
    (out / "pipeline_result.json").write_text(pipe_res.model_dump_json(indent=2), encoding="utf-8")
    return pipe_res
