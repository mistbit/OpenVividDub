"""Discovery and inspection of `benchmarks/cases/<id>/case.yaml` and `ground_truth/`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from open_vivid_dub.schemas import CaseSpec

EXPECTED_GT_FILES = {
    "vocals": "vocals.wav",
    "bgm": "bgm.wav",
    "transcript": "transcript.json",
    "diarization": "diarization.rttm",
    "translation_en": "translation_en.json",
    "clean_video": "clean_video.mp4",
    "subtitle_masks": "subtitle_masks.json",
}


@dataclass(slots=True)
class CaseAvailability:
    spec: CaseSpec
    case_dir: Path
    input_media: Path | None
    ground_truth_files: dict[str, Path]

    @property
    def is_ready(self) -> bool:
        return self.input_media is not None and self.input_media.exists()


def load_case(case_dir: Path) -> CaseSpec:
    yaml_path = case_dir / "case.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing case.yaml in {case_dir}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    return CaseSpec.model_validate(raw)


def inspect_case(case_dir: Path) -> CaseAvailability:
    spec = load_case(case_dir)
    input_media: Path | None = None
    for ext in ("mp4", "mov", "mkv", "wav"):
        candidate = case_dir / f"input.{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            input_media = candidate
            break

    gt_dir = case_dir / "ground_truth"
    present_gt: dict[str, Path] = {}
    if gt_dir.exists():
        for key, filename in EXPECTED_GT_FILES.items():
            fp = gt_dir / filename
            if fp.exists() and fp.stat().st_size > 0:
                present_gt[key] = fp

    return CaseAvailability(
        spec=spec,
        case_dir=case_dir.resolve(),
        input_media=input_media,
        ground_truth_files=present_gt,
    )


def discover_cases(benchmarks_root: Path) -> list[CaseAvailability]:
    cases_dir = benchmarks_root / "cases"
    if not cases_dir.exists():
        return []
    results: list[CaseAvailability] = []
    for child in sorted(cases_dir.iterdir()):
        if child.is_dir() and (child / "case.yaml").exists():
            results.append(inspect_case(child))
    return results
