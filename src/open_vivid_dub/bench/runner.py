"""Benchmark execution orchestrator over ready `benchmarks/cases/*` entries."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from open_vivid_dub.atoms.dub import dub, verify_dub
from open_vivid_dub.atoms.erase import detect_subs, erase, verify_detect_subs, verify_erase
from open_vivid_dub.atoms.ingest import ingest, probe_media, verify_ingest
from open_vivid_dub.atoms.mix import mix, verify_mix
from open_vivid_dub.atoms.render import render, verify_render
from open_vivid_dub.atoms.separate import separate, verify_separate
from open_vivid_dub.atoms.transcribe import transcribe, verify_transcribe
from open_vivid_dub.atoms.translate import translate, verify_translate
from open_vivid_dub.bench.loader import CaseAvailability, discover_cases
from open_vivid_dub.bench.report import save_report
from open_vivid_dub.config import get_settings
from open_vivid_dub.providers.base import (
    BaseDubber,
    BaseSeparator,
    BaseSubDetector,
    BaseSubEraser,
    BaseTranscriber,
    BaseTranslator,
)
from open_vivid_dub.providers.dubbers import DUBBER_REGISTRY
from open_vivid_dub.providers.erasers import SUB_DETECTOR_REGISTRY, SUB_ERASER_REGISTRY
from open_vivid_dub.providers.separators import SEPARATOR_REGISTRY
from open_vivid_dub.providers.transcribers import TRANSCRIBER_REGISTRY, extract_speaker_refs
from open_vivid_dub.providers.translators import TRANSLATOR_REGISTRY
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    BenchmarkRunSummary,
    CaseEvalSummary,
    CheckStatus,
    DubManifest,
    EraseResult,
    IngestResult,
    MixResult,
    SeparateResult,
    SpeakerRef,
    SubtitleMaskDoc,
    TranscriptDoc,
    TranslatedDoc,
)

IMPLEMENTED_ATOMS = (
    "ingest",
    "separate",
    "transcribe",
    "translate",
    "dub",
    "mix",
    "detect_subs",
    "erase",
    "render",
)


def _current_git_sha(cwd: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "uncommitted"


def _aggregate_status(statuses: list[CheckStatus]) -> CheckStatus:
    if not statuses:
        return CheckStatus.SKIP
    if CheckStatus.FAIL in statuses:
        return CheckStatus.FAIL
    if CheckStatus.WARN in statuses:
        return CheckStatus.WARN
    if all(s == CheckStatus.SKIP for s in statuses):
        return CheckStatus.SKIP
    return CheckStatus.PASS


def _run_case_atoms(
    case: CaseAvailability,
    atoms: list[str],
    run_work_dir: Path,
    *,
    separator_instance: BaseSeparator | None = None,
    transcriber_instance: BaseTranscriber | None = None,
    translator_instance: BaseTranslator | None = None,
    dubber_instance: BaseDubber | None = None,
    sub_detector_instance: BaseSubDetector | None = None,
    sub_eraser_instance: BaseSubEraser | None = None,
    diarize: bool = True,
    enable_llm_judge: bool = False,
    dub_eval_wer_sim: bool = True,
) -> CaseEvalSummary:
    if not case.is_ready or case.input_media is None:
        return CaseEvalSummary(
            case_id=case.spec.id,
            category=case.spec.category,
            status=CheckStatus.SKIP,
            atom_results=[
                AtomEvalResult(
                    atom=",".join(atoms),
                    status=CheckStatus.SKIP,
                )
            ],
        )

    case_work = run_work_dir / case.spec.id
    atom_results: list[AtomEvalResult] = []
    ingest_res: IngestResult | None = None
    sep_res: SeparateResult | None = None
    transcript_doc: TranscriptDoc | None = None
    translated_doc: TranslatedDoc | None = None
    dub_manifest: DubManifest | None = None
    mix_res: MixResult | None = None
    mask_doc: SubtitleMaskDoc | None = None
    erase_res: EraseResult | None = None

    for atom in atoms:
        if atom == "ingest":
            ingest_res = ingest(case.input_media, case_work / "01_ingest")
            eval_res = verify_ingest(
                ingest_res,
                case_id=case.spec.id,
                max_av_drift_ms=case.spec.thresholds.ingest_av_drift_max_ms,
                expect_video=(case.spec.aspect_ratio != "audio"),
            )
            atom_results.append(eval_res)
        elif atom == "separate":
            if ingest_res is None:
                ingest_res = ingest(case.input_media, case_work / "01_ingest")
            sep_res = separate(
                Path(ingest_res.audio_48k_path),
                case_work / "02_separate",
                separator_instance=separator_instance,
                release_memory=False,
            )
            eval_res = verify_separate(
                sep_res,
                case_id=case.spec.id,
                gt_vocals_path=case.ground_truth_files.get("vocals"),
                gt_bgm_path=case.ground_truth_files.get("bgm"),
                min_sisdr_db=case.spec.thresholds.separate_sisdr_min_db,
            )
            atom_results.append(eval_res)
        elif atom == "transcribe":
            if sep_res is not None:
                vocals_in = Path(sep_res.vocals_path)
            elif case.ground_truth_files.get("vocals") is not None:
                vocals_in = case.ground_truth_files["vocals"]
            else:
                if ingest_res is None:
                    ingest_res = ingest(case.input_media, case_work / "01_ingest")
                vocals_in = Path(ingest_res.audio_48k_path)

            transcript_doc = transcribe(
                vocals_in,
                case_work / "03_transcribe",
                language=case.spec.source_lang,
                diarize=diarize,
                transcriber_instance=transcriber_instance,
                release_memory=False,
            )
            eval_res = verify_transcribe(
                transcript_doc,
                case_id=case.spec.id,
                gt_transcript_path=case.ground_truth_files.get("transcript"),
                gt_rttm_path=case.ground_truth_files.get("diarization"),
                max_cer=case.spec.thresholds.asr_cer_max,
                max_der=case.spec.thresholds.diarization_der_max,
            )
            atom_results.append(eval_res)
        elif atom == "translate":
            tr_in: TranscriptDoc | Path | None = (
                transcript_doc
                if transcript_doc is not None
                else case.ground_truth_files.get("transcript")
            )
            if tr_in is None:
                atom_results.append(
                    AtomEvalResult(
                        atom="translate",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="translate",
                                location="input",
                                reason="No transcript available (run transcribe or provide GT).",
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue
            target_lang = case.spec.target_langs[0] if case.spec.target_langs else "en"
            translated_doc = translate(
                tr_in,
                case_work / "04_translate",
                target_lang=target_lang,
                glossary=case.spec.glossary or None,
                category=case.spec.category,
                max_cps_ratio=case.spec.thresholds.translate_max_cps_ratio,
                translator_instance=translator_instance,
            )
            eval_res = verify_translate(
                translated_doc,
                case_id=case.spec.id,
                category=case.spec.category,
                glossary=case.spec.glossary or None,
                gt_translation_path=case.ground_truth_files.get("translation_en"),
                max_cps_ratio=case.spec.thresholds.translate_max_cps_ratio,
                min_mqm_score=case.spec.thresholds.translate_mqm_min,
                enable_llm_judge=enable_llm_judge,
            )
            atom_results.append(eval_res)
        elif atom == "dub":
            dub_tr_in: TranslatedDoc | Path | None = (
                translated_doc
                if translated_doc is not None
                else case.ground_truth_files.get("translation_en")
            )
            if dub_tr_in is None:
                atom_results.append(
                    AtomEvalResult(
                        atom="dub",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="dub",
                                location="input",
                                reason=(
                                    "No translation available (run `-a translate -a dub` "
                                    "or provide GT translation_en.json)."
                                ),
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue

            dub_dir = case_work / "05_dub"
            refs: list[SpeakerRef] = []
            if transcript_doc is not None and transcript_doc.speaker_refs:
                refs = list(transcript_doc.speaker_refs)
            else:
                if sep_res is not None:
                    vocals_for_refs = Path(sep_res.vocals_path)
                elif case.ground_truth_files.get("vocals") is not None:
                    vocals_for_refs = case.ground_truth_files["vocals"]
                else:
                    if ingest_res is None:
                        ingest_res = ingest(case.input_media, case_work / "01_ingest")
                    vocals_for_refs = Path(ingest_res.audio_48k_path)

                gt_tr_path = case.ground_truth_files.get("transcript")
                if gt_tr_path is not None and gt_tr_path.exists():
                    gt_tr_doc = TranscriptDoc.model_validate_json(
                        gt_tr_path.read_text(encoding="utf-8")
                    )
                    refs = extract_speaker_refs(vocals_for_refs, gt_tr_doc.segments, dub_dir)

            if not refs:
                atom_results.append(
                    AtomEvalResult(
                        atom="dub",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="dub",
                                location="speaker_refs",
                                reason="No speaker reference clips available for dubbing.",
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue

            dub_manifest = dub(
                dub_tr_in,
                refs,
                dub_dir,
                dubber_instance=dubber_instance,
                release_memory=False,
            )
            eval_res = verify_dub(
                dub_manifest,
                speaker_refs=refs,
                case_id=case.spec.id,
                max_roundtrip_wer=case.spec.thresholds.dub_roundtrip_wer_max,
                min_speaker_sim=case.spec.thresholds.dub_speaker_sim_min,
                max_duration_ratio=case.spec.thresholds.translate_max_cps_ratio,
                compute_wer=dub_eval_wer_sim,
                compute_sim=dub_eval_wer_sim,
                manifest_path=dub_dir / "dub_manifest.json",
            )
            atom_results.append(eval_res)
        elif atom == "mix":
            if dub_manifest is None:
                atom_results.append(
                    AtomEvalResult(
                        atom="mix",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="mix",
                                location="input",
                                reason="No DubManifest available (chain `-a dub -a mix`).",
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue

            bgm_in: Path | None = None
            if sep_res is not None:
                bgm_in = Path(sep_res.bgm_path)
            elif case.ground_truth_files.get("bgm") is not None:
                bgm_in = case.ground_truth_files["bgm"]

            total_dur: float | None = None
            if ingest_res is not None:
                total_dur = ingest_res.media_info.duration_sec
            elif transcript_doc is not None and transcript_doc.duration_sec > 0:
                total_dur = transcript_doc.duration_sec

            mix_res = mix(
                dub_manifest,
                case_work / "06_mix",
                bgm_path=bgm_in,
                translated=translated_doc or case.ground_truth_files.get("translation_en"),
                total_duration_sec=total_dur,
                target_lufs=case.spec.thresholds.mix_target_lufs,
                max_true_peak_dbtp=case.spec.thresholds.mix_true_peak_max_dbtp,
            )
            eval_res = verify_mix(
                mix_res,
                case_id=case.spec.id,
                target_lufs=case.spec.thresholds.mix_target_lufs,
                lufs_tolerance=case.spec.thresholds.mix_lufs_tolerance,
                max_true_peak_dbtp=case.spec.thresholds.mix_true_peak_max_dbtp,
                max_speed_ratio=case.spec.thresholds.translate_max_cps_ratio,
            )
            atom_results.append(eval_res)
        elif atom == "detect_subs":
            if case.spec.aspect_ratio == "audio":
                atom_results.append(
                    AtomEvalResult(
                        atom="detect_subs",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="detect_subs",
                                location="input",
                                reason="Audio-only case skipped for subtitle detection.",
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue
            video_in = Path(ingest_res.video_path) if ingest_res is not None else case.input_media
            mask_doc = detect_subs(
                video_in,
                case_work / "07_erase",
                detector_instance=sub_detector_instance,
            )
            eval_res = verify_detect_subs(
                mask_doc,
                case_id=case.spec.id,
                gt_mask_path=case.ground_truth_files.get("subtitle_masks"),
                max_false_positive_rate=case.spec.thresholds.erase_false_positive_max,
            )
            atom_results.append(eval_res)
        elif atom == "erase":
            if case.spec.aspect_ratio == "audio":
                atom_results.append(
                    AtomEvalResult(
                        atom="erase",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="erase",
                                location="input",
                                reason="Audio-only case skipped for subtitle erasure.",
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue
            video_in = Path(ingest_res.video_path) if ingest_res is not None else case.input_media
            if mask_doc is None:
                mask_doc = detect_subs(
                    video_in,
                    case_work / "07_erase",
                    detector_instance=sub_detector_instance,
                )
            erase_res = erase(
                video_in,
                mask_doc,
                case_work / "07_erase",
                eraser_instance=sub_eraser_instance,
            )
            eval_res = verify_erase(
                erase_res,
                case_id=case.spec.id,
                gt_clean_video_path=case.ground_truth_files.get("clean_video"),
                gt_mask_path=case.ground_truth_files.get("subtitle_masks"),
            )
            atom_results.append(eval_res)
        elif atom == "render":
            if case.spec.aspect_ratio == "audio":
                atom_results.append(
                    AtomEvalResult(
                        atom="render",
                        status=CheckStatus.SKIP,
                        anomalies=[
                            AnomalyItem(
                                case_id=case.spec.id,
                                atom="render",
                                location="input",
                                reason="Audio-only case skipped for video rendering.",
                                severity=CheckStatus.SKIP,
                            )
                        ],
                    )
                )
                continue

            if erase_res is not None:
                vid_for_render = Path(erase_res.clean_video_path)
            elif case.ground_truth_files.get("clean_video") is not None:
                vid_for_render = case.ground_truth_files["clean_video"]
            elif ingest_res is not None:
                vid_for_render = Path(ingest_res.video_path)
            else:
                vid_for_render = case.input_media

            audio_for_render = Path(mix_res.dubbed_audio_path) if mix_res is not None else None
            sub_doc_in: Path | TranslatedDoc | None = None
            if mix_res is not None:
                sub_doc_in = Path(mix_res.aligned_doc_path)
            elif translated_doc is not None:
                sub_doc_in = translated_doc
            elif case.ground_truth_files.get("translation_en") is not None:
                sub_doc_in = case.ground_truth_files["translation_en"]

            src_info = probe_media(vid_for_render)
            exp_w = src_info.video.width if src_info.video else None
            exp_h = src_info.video.height if src_info.video else None

            render_res = render(
                vid_for_render,
                case_work / "08_render",
                audio_path=audio_for_render,
                aligned_doc=sub_doc_in,
                burn_subtitles=sub_doc_in is not None,
                box_backdrop=(case.spec.category == "drama" and case.spec.aspect_ratio == "9:16"),
            )
            eval_res = verify_render(
                render_res,
                case_id=case.spec.id,
                expected_width=exp_w,
                expected_height=exp_h,
                max_av_drift_ms=case.spec.thresholds.ingest_av_drift_max_ms,
            )
            atom_results.append(eval_res)
        else:
            atom_results.append(
                AtomEvalResult(
                    atom=atom,
                    status=CheckStatus.SKIP,
                    anomalies=[
                        AnomalyItem(
                            case_id=case.spec.id,
                            atom=atom,
                            location="runner",
                            reason=f"Atom '{atom}' is not implemented yet.",
                            severity=CheckStatus.SKIP,
                        )
                    ],
                )
            )

    total_elapsed = round(sum(a.elapsed_sec for a in atom_results), 3)
    total_cost = round(sum(a.estimated_cost_cny for a in atom_results), 4)
    return CaseEvalSummary(
        case_id=case.spec.id,
        category=case.spec.category,
        status=_aggregate_status([a.status for a in atom_results]),
        atom_results=atom_results,
        total_elapsed_sec=total_elapsed,
        total_cost_cny=total_cost,
    )


def run_benchmark(
    benchmarks_root: Path,
    *,
    case_ids: list[str] | None = None,
    atoms: list[str] | None = None,
    baseline_summary_path: Path | None = None,
    work_root: Path | None = None,
    separator_provider: str | None = None,
    asr_provider: str | None = None,
    translate_provider: str | None = None,
    translate_model: str | None = None,
    dub_provider: str | None = None,
    dub_model: str | None = None,
    detect_provider: str | None = None,
    erase_provider: str | None = None,
    diarize: bool = True,
    enable_llm_judge: bool = False,
    dub_eval_wer_sim: bool = True,
) -> tuple[BenchmarkRunSummary, Path, Path]:
    """Execute specified atoms across discovered cases and persist summary.json + report.md."""
    root = benchmarks_root.resolve()
    selected_atoms = atoms or ["ingest"]
    discovered = discover_cases(root)
    if case_ids:
        wanted = set(case_ids)
        discovered = [c for c in discovered if c.spec.id in wanted]

    now = datetime.now(UTC)
    git_sha = _current_git_sha(root.parent)
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{git_sha}"
    report_dir = root / "reports" / run_id
    run_work_dir = (work_root or (root.parent / "work" / "bench" / run_id)).resolve()

    providers_used: dict[str, str] = {"ingest": "ffmpeg+ffprobe"}
    sep_instance: BaseSeparator | None = None
    if "separate" in selected_atoms:
        sep_name = separator_provider or get_settings().separator_provider
        sep_instance = SEPARATOR_REGISTRY.create(sep_name)
        providers_used["separate"] = sep_name

    asr_instance: BaseTranscriber | None = None
    if "transcribe" in selected_atoms:
        asr_name = asr_provider or get_settings().asr_provider
        asr_instance = TRANSCRIBER_REGISTRY.create(asr_name)
        providers_used["transcribe"] = asr_name + ("+pyannote3.1" if diarize else "")

    tr_instance: BaseTranslator | None = None
    if "translate" in selected_atoms:
        tr_name = translate_provider or get_settings().translate_provider
        tr_kw: dict[str, object] = {}
        if translate_model is not None:
            tr_kw["model"] = translate_model
        tr_instance = TRANSLATOR_REGISTRY.create(tr_name, **tr_kw)
        providers_used["translate"] = f"{tr_name}:{getattr(tr_instance, 'model', 'default')}"

    dub_instance: BaseDubber | None = None
    if "dub" in selected_atoms:
        dub_name = dub_provider or get_settings().dub_provider
        dub_kw: dict[str, object] = {}
        if dub_model is not None:
            dub_kw["model_id"] = dub_model
        dub_instance = DUBBER_REGISTRY.create(dub_name, **dub_kw)
        providers_used["dub"] = f"{dub_name}:{getattr(dub_instance, 'model_id', 'default')}"

    if "mix" in selected_atoms:
        providers_used["mix"] = "ffmpeg+rubberband+pyloudnorm"

    sub_detector_instance: BaseSubDetector | None = None
    if "detect_subs" in selected_atoms or "erase" in selected_atoms:
        det_name = detect_provider or get_settings().detect_subs_provider
        sub_detector_instance = SUB_DETECTOR_REGISTRY.create(det_name)
        providers_used["detect_subs"] = sub_detector_instance.name

    sub_eraser_instance: BaseSubEraser | None = None
    if "erase" in selected_atoms:
        erase_name = erase_provider or get_settings().erase_provider
        sub_eraser_instance = SUB_ERASER_REGISTRY.create(erase_name)
        providers_used["erase"] = erase_name

    if "render" in selected_atoms:
        providers_used["render"] = "ffmpeg+libass+videotoolbox"

    case_summaries: list[CaseEvalSummary] = []
    all_anomalies: list[AnomalyItem] = []

    try:
        for case in discovered:
            cs = _run_case_atoms(
                case,
                selected_atoms,
                run_work_dir,
                separator_instance=sep_instance,
                transcriber_instance=asr_instance,
                translator_instance=tr_instance,
                dubber_instance=dub_instance,
                sub_detector_instance=sub_detector_instance,
                sub_eraser_instance=sub_eraser_instance,
                diarize=diarize,
                enable_llm_judge=enable_llm_judge,
                dub_eval_wer_sim=dub_eval_wer_sim,
            )
            case_summaries.append(cs)
            for atom_res in cs.atom_results:
                all_anomalies.extend(atom_res.anomalies)
    finally:
        if sep_instance is not None and hasattr(sep_instance, "unload"):
            sep_instance.unload()  # type: ignore[attr-defined]
        if asr_instance is not None and hasattr(asr_instance, "unload"):
            asr_instance.unload()  # type: ignore[attr-defined]
        if dub_instance is not None and hasattr(dub_instance, "release"):
            dub_instance.release()  # type: ignore[attr-defined]

    # Sort anomalies: FAIL first, then WARN, then SKIP
    severity_rank = {
        CheckStatus.FAIL: 0,
        CheckStatus.WARN: 1,
        CheckStatus.SKIP: 2,
        CheckStatus.PASS: 3,
    }
    all_anomalies.sort(key=lambda a: severity_rank.get(a.severity, 99))

    summary = BenchmarkRunSummary(
        run_id=run_id,
        timestamp_iso=now.isoformat(timespec="seconds"),
        git_sha=git_sha,
        providers=providers_used,
        overall_status=_aggregate_status([c.status for c in case_summaries]),
        cases=case_summaries,
        top_anomalies=all_anomalies[:10],
        total_elapsed_sec=round(sum(c.total_elapsed_sec for c in case_summaries), 3),
        total_cost_cny=round(sum(c.total_cost_cny for c in case_summaries), 4),
    )

    baseline: BenchmarkRunSummary | None = None
    if baseline_summary_path is not None and baseline_summary_path.exists():
        baseline = BenchmarkRunSummary.model_validate_json(
            baseline_summary_path.read_text(encoding="utf-8")
        )

    json_path, md_path = save_report(summary, report_dir, baseline=baseline)
    return summary, json_path, md_path
