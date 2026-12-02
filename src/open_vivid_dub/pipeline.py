"""End-to-end 8-atom video localization pipeline supporting VividDub's 3 turnkey solutions."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from open_vivid_dub.atoms.dub import dub
from open_vivid_dub.atoms.erase import detect_subs, erase
from open_vivid_dub.atoms.ingest import ingest
from open_vivid_dub.atoms.mix import mix
from open_vivid_dub.atoms.render import render
from open_vivid_dub.atoms.separate import separate
from open_vivid_dub.atoms.transcribe import transcribe
from open_vivid_dub.atoms.translate import translate
from open_vivid_dub.schemas import RenderResult, SubtitleStyle

SolutionMode = Literal["full", "dub", "sub"]


class PipelineResult(BaseModel):
    """Summary manifest of a full end-to-end `ovd run` localization execution."""

    schema_version: str = "1.0"
    solution: SolutionMode
    source_uri: str
    output_dir: str
    final_video_path: str
    srt_path: str | None = None
    ass_path: str | None = None
    steps_executed: list[str] = Field(default_factory=list)
    total_elapsed_sec: float = Field(ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)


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
    erase_hardsubs: bool | None = None,
    separator_provider: str | None = None,
    asr_provider: str | None = None,
    translate_provider: str | None = None,
    translate_model: str | None = None,
    dub_provider: str | None = None,
    detect_provider: str | None = None,
    erase_provider: str | None = None,
    erase_mode: Literal["fast", "clean"] = "fast",
) -> PipelineResult:
    """Execute an end-to-end localization pipeline (`full`, `dub`, or `sub`) over all 8 atoms."""
    t0 = time.perf_counter()
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    steps: list[str] = []
    total_cost = 0.0

    # Step 01: Ingest
    ingest_res = ingest(source, out / "01_ingest")
    steps.append("01_ingest")

    # Step 02: Separate vocals & BGM (needed for dubbing and cleaner ASR)
    sep_res = separate(
        Path(ingest_res.audio_48k_path),
        out / "02_separate",
        provider=separator_provider,
    )
    steps.append("02_separate")

    # Step 03: Transcribe + diarize + clean speaker reference extraction
    transcript_doc = transcribe(
        Path(sep_res.vocals_path),
        out / "03_transcribe",
        provider=asr_provider,
        language=source_lang,
        diarize=diarize,
    )
    steps.append("03_transcribe")

    # Step 04: Context- & duration-aware spoken dubbing translation
    translated_doc = translate(
        transcript_doc,
        out / "04_translate",
        provider=translate_provider,
        model=translate_model,
        target_lang=target_lang,
        glossary=glossary,
        category=category,
    )
    total_cost += translated_doc.estimated_cost_cny
    steps.append("04_translate")

    # Steps 05 & 06: Voice-cloned dubbing + alignment/ducking/EBU R128 mastering
    dubbed_audio_path: Path | None = None
    aligned_for_render: Path | object = translated_doc
    if solution in {"full", "dub"}:
        dub_manifest = dub(
            translated_doc,
            transcript_doc.speaker_refs,
            out / "05_dub",
            provider=dub_provider,
        )
        total_cost += dub_manifest.estimated_cost_cny
        steps.append("05_dub")

        mix_res = mix(
            dub_manifest,
            out / "06_mix",
            bgm_path=Path(sep_res.bgm_path),
            translated=translated_doc,
            total_duration_sec=ingest_res.media_info.duration_sec,
        )
        dubbed_audio_path = Path(mix_res.dubbed_audio_path)
        aligned_for_render = Path(mix_res.aligned_doc_path)
        steps.append("06_mix")

    # Step 07: Hard-subtitle detection + erasure (for `full` and `sub` solutions)
    video_for_render = Path(ingest_res.video_path)
    do_erase = erase_hardsubs if erase_hardsubs is not None else (solution in {"full", "sub"})
    if do_erase and ingest_res.media_info.video is not None:
        mask_doc = detect_subs(video_for_render, out / "07_erase", provider=detect_provider)
        steps.append("07a_detect_subs")
        if any(e.category == "subtitle" for e in mask_doc.events):
            erase_res = erase(
                video_for_render,
                mask_doc,
                out / "07_erase",
                provider=erase_provider,
                mode=erase_mode,
            )
            total_cost += erase_res.estimated_cost_cny
            video_for_render = Path(erase_res.clean_video_path)
            steps.append("07b_erase")

    # Step 08: Adaptive ASS/SRT generation + VideoToolbox/x264 final render
    burn_subs = solution in {"full", "sub"}
    style = SubtitleStyle(bilingual=bilingual)
    render_res: RenderResult = render(
        video_for_render,
        out / "08_render",
        audio_path=dubbed_audio_path,
        aligned_doc=aligned_for_render,  # type: ignore[arg-type]
        style=style,
        burn_subtitles=burn_subs,
        box_backdrop=box_backdrop,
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
