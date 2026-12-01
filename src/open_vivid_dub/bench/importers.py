"""Importers for OpenDataLab / external Chinese ground-truth datasets (BSTC, CH-SIMS, BOVText)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import yaml

from open_vivid_dub.atoms.ingest import probe_media
from open_vivid_dub.schemas import (
    BBox,
    CaseSpec,
    Segment,
    SubtitleMaskDoc,
    SubtitleMaskEvent,
    TranscriptDoc,
    TranslatedDoc,
    TranslatedSegment,
)


def import_ch_sims(
    source_dir: Path,
    benchmarks_root: Path,
    *,
    max_clips: int = 20,
) -> list[Path]:
    """Import CH-SIMS / CH-SIMS v2 Mandarin emotional movie clips into `tc04_drama_high_emotion`.

    Expects `label.csv` and `Raw/<video_id>/<clip_id>.mp4` under `source_dir`.
    """
    src = source_dir.resolve()
    label_csv = src / "label.csv"
    if not label_csv.exists():
        matches = list(src.rglob("label.csv"))
        if not matches:
            raise FileNotFoundError(f"Could not find CH-SIMS label.csv under {src}")
        label_csv = matches[0]
        src = label_csv.parent

    out_root = benchmarks_root.resolve() / "datasets" / "ch_sims_zh"
    clips_dir = out_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    imported: list[dict[str, object]] = []
    copied_paths: list[Path] = []

    with label_csv.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if len(imported) >= max_clips:
                break
            vid = (row.get("video_id") or "").strip()
            cid = (row.get("clip_id") or "").strip()
            text = (row.get("text") or "").strip()
            annotation = (row.get("annotation") or row.get("label") or "neutral").strip()
            # Prefer strongly expressive clips (abs(sentiment) >= 0.6) when numeric label exists
            try:
                score = float(row.get("label") or 0.0)
                if abs(score) < 0.6:
                    continue
            except ValueError:
                score = 0.0

            video_file = src / "Raw" / vid / f"{cid}.mp4"
            if not video_file.exists():
                continue
            dest = clips_dir / f"{vid}_{cid}.mp4"
            if not dest.exists():
                shutil.copy2(video_file, dest)
            copied_paths.append(dest)
            imported.append(
                {
                    "clip_key": f"{vid}_{cid}",
                    "video_path": str(dest),
                    "zh_text": text,
                    "emotion_label": annotation,
                    "sentiment_score": score,
                }
            )

    manifest = out_root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"dataset": "ch-sims", "count": len(imported), "items": imported},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Also populate `tc04_drama_high_emotion` with the strongest emotional clip if available
    if imported:
        tc04 = benchmarks_root.resolve() / "cases" / "tc04_drama_high_emotion"
        gt_dir = tc04 / "ground_truth"
        gt_dir.mkdir(parents=True, exist_ok=True)
        lead = imported[0]
        lead_video = Path(str(lead["video_path"]))
        shutil.copy2(lead_video, tc04 / "input.mp4")
        info = probe_media(tc04 / "input.mp4")
        doc = TranscriptDoc(
            provider="ground_truth",
            source_audio_path=str(tc04 / "input.mp4"),
            language="zh",
            duration_sec=info.duration_sec,
            segments=[
                Segment(
                    segment_id="seg_0001",
                    start_sec=0.0,
                    end_sec=max(0.5, info.duration_sec),
                    text=str(lead["zh_text"]),
                    speaker_id="SPEAKER_00",
                    emotion=str(lead["emotion_label"]),
                )
            ],
            elapsed_sec=0.0,
        )
        (gt_dir / "transcript.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")

    return copied_paths


def import_bovtext(
    source_dir: Path,
    benchmarks_root: Path,
    *,
    vtlayout_csv: Path | None = None,
    max_videos: int = 20,
) -> Path:
    """Import BOVText Chinese short videos + optional TencentARC/VTLayout 4-class labels."""
    src = source_dir.resolve()
    out_dir = benchmarks_root.resolve() / "datasets" / "bovtext_zh"
    videos_out = out_dir / "videos"
    videos_out.mkdir(parents=True, exist_ok=True)

    category_map: dict[str, str] = {}
    if vtlayout_csv is not None and vtlayout_csv.exists():
        with vtlayout_csv.open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                key = row.get("track_id") or row.get("id") or ""
                cat = (row.get("category") or row.get("label") or "subtitle").strip().lower()
                if key and cat in {"subtitle", "title", "scene", "logo"}:
                    category_map[key] = cat

    videos = sorted(src.rglob("*.mp4"))[:max_videos]
    records: list[dict[str, object]] = []
    for vid in videos:
        dest = videos_out / vid.name
        if not dest.exists():
            shutil.copy2(vid, dest)
        # Look for sibling annotation JSON with same stem
        ann_candidates = list(src.rglob(f"{vid.stem}.json"))
        ann_path = str(ann_candidates[0]) if ann_candidates else ""
        records.append(
            {
                "video_id": vid.stem,
                "video_path": str(dest),
                "annotation_path": ann_path,
                "vtlayout_classes_loaded": len(category_map),
            }
        )

    manifest = out_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"dataset": "bovtext", "count": len(records), "items": records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if videos:
        tc06 = benchmarks_root.resolve() / "cases" / "tc06_real_short_bovtext"
        gt_dir = tc06 / "ground_truth"
        gt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(videos[0], tc06 / "input.mp4")
        info = probe_media(tc06 / "input.mp4")
        if info.video:
            stub_doc = SubtitleMaskDoc(
                provider="bovtext_import",
                video_path=str(tc06 / "input.mp4"),
                width=info.video.width,
                height=info.video.height,
                fps=info.video.fps,
                events=[
                    SubtitleMaskEvent(
                        event_id="placeholder_0001",
                        start_sec=0.0,
                        end_sec=max(0.5, info.duration_sec),
                        start_frame=0,
                        end_frame=max(1, int(info.duration_sec * info.video.fps)),
                        bbox=BBox(
                            x1=0,
                            y1=int(info.video.height * 0.8),
                            x2=info.video.width,
                            y2=info.video.height,
                        ),
                        text="",
                        category="subtitle",
                    )
                ],
                elapsed_sec=0.0,
            )
            (gt_dir / "subtitle_masks.json").write_text(
                stub_doc.model_dump_json(indent=2), encoding="utf-8"
            )

    return manifest


def import_bstc(
    source_dir: Path,
    benchmarks_root: Path,
    *,
    max_talks: int = 5,
) -> Path:
    """Import BSTC (Baidu Speech Translation Corpus) Mandarin lectures + human EN translations."""
    src = source_dir.resolve()
    out_dir = benchmarks_root.resolve() / "datasets" / "bstc_zh_en"
    out_dir.mkdir(parents=True, exist_ok=True)

    wavs = sorted(src.rglob("*.wav"))[:max_talks]
    items: list[dict[str, str]] = []
    for wav in wavs:
        dest = out_dir / wav.name
        if not dest.exists():
            shutil.copy2(wav, dest)
        zh_txt = wav.with_suffix(".zh.txt")
        en_txt = wav.with_suffix(".en.txt")
        items.append(
            {
                "talk_id": wav.stem,
                "wav_path": str(dest),
                "zh_transcript": zh_txt.read_text(encoding="utf-8").strip()
                if zh_txt.exists()
                else "",
                "en_translation": en_txt.read_text(encoding="utf-8").strip()
                if en_txt.exists()
                else "",
            }
        )

    manifest = out_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"dataset": "bstc", "count": len(items), "items": items}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    # Create a dedicated BSTC case if paired text exists
    if items and items[0]["zh_transcript"]:
        cdir = benchmarks_root.resolve() / "cases" / "l2_bstc_lecture_01"
        gt = cdir / "ground_truth"
        gt.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(items[0]["wav_path"]), cdir / "input.wav")
        info = probe_media(cdir / "input.wav")
        spec = CaseSpec(
            id="l2_bstc_lecture_01",
            title="[L2-BSTC] Real Mandarin Public Lecture with Human English Translation",
            category="knowledge",
            aspect_ratio="audio",
            tier="A_public",
            source_datasets=["BSTC development_data"],
        )
        (cdir / "case.yaml").write_text(
            yaml.safe_dump(spec.model_dump(mode="json"), allow_unicode=True), encoding="utf-8"
        )
        seg = Segment(
            segment_id="seg_0001",
            start_sec=0.0,
            end_sec=max(1.0, info.duration_sec),
            text=items[0]["zh_transcript"],
        )
        (gt / "transcript.json").write_text(
            TranscriptDoc(
                provider="ground_truth",
                source_audio_path=str(cdir / "input.wav"),
                duration_sec=info.duration_sec,
                segments=[seg],
                elapsed_sec=0.0,
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )
        if items[0]["en_translation"]:
            tseg = TranslatedSegment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=max(1.0, info.duration_sec),
                source_text=items[0]["zh_transcript"],
                translated_text=items[0]["en_translation"],
                target_duration_sec=max(1.0, info.duration_sec),
            )
            (gt / "translation_en.json").write_text(
                TranslatedDoc(
                    provider="ground_truth",
                    model="human_interpreter",
                    segments=[tseg],
                    elapsed_sec=0.0,
                ).model_dump_json(indent=2),
                encoding="utf-8",
            )
    return manifest
