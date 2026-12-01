"""Automated verification, benchmark case specification, and report schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class CheckStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


class MetricItem(BaseModel):
    name: str
    value: float | int | str | bool
    unit: str = ""
    threshold: str = ""
    higher_is_better: bool | None = None
    status: CheckStatus = CheckStatus.PASS
    note: str = ""


class AnomalyItem(BaseModel):
    """Pointer to a specific bad segment or frame for rapid human/CI triage."""

    case_id: str
    atom: str
    location: str
    reason: str
    severity: CheckStatus = CheckStatus.WARN
    artifact_path: str | None = None


class AtomEvalResult(BaseModel):
    """Verification result emitted by each atom's `verify_*` evaluator."""

    atom: str
    provider: str = "builtin"
    status: CheckStatus
    used_ground_truth: bool = False
    metrics: list[MetricItem] = Field(default_factory=list)
    anomalies: list[AnomalyItem] = Field(default_factory=list)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)


class CaseThresholds(BaseModel):
    """Default Pass thresholds customizable per case category."""

    ingest_av_drift_max_ms: float = 50.0
    separate_sisdr_min_db: float = 12.0
    separate_bgm_vad_max_ratio: float = 0.03
    asr_cer_max: float = 0.05
    diarization_der_max: float = 0.10
    translate_max_cps_ratio: float = 1.25
    translate_mqm_min: float = 82.0
    dub_roundtrip_wer_max: float = 0.05
    dub_speaker_sim_min: float = 0.65
    dub_utmos_min: float = 3.8
    dub_emotion_sim_min: float = 0.70
    mix_target_lufs: float = -14.0
    mix_lufs_tolerance: float = 1.0
    mix_true_peak_max_dbtp: float = -1.0
    erase_residual_ocr_max: float = 0.01
    erase_false_positive_max: float = 0.05
    erase_lpips_max: float = 0.05


class CaseSpec(BaseModel):
    """Schema of `benchmarks/cases/<case_id>/case.yaml`."""

    id: str
    title: str
    category: Literal["knowledge", "drama", "mixed"]
    aspect_ratio: str = "16:9"
    source_lang: str = "zh"
    target_langs: list[str] = Field(default_factory=lambda: ["en"])
    tier: Literal["A_public", "B_synthetic", "C_real"] = "B_synthetic"
    source_datasets: list[str] = Field(default_factory=list)
    has_bgm: bool = False
    has_hardsub: bool = False
    has_watermark_distractor: bool = False
    expected_speakers: int = Field(default=1, ge=1)
    glossary: dict[str, str] = Field(default_factory=dict)
    thresholds: CaseThresholds = Field(default_factory=CaseThresholds)
    notes: str = ""


class CaseEvalSummary(BaseModel):
    case_id: str
    category: str
    status: CheckStatus
    atom_results: list[AtomEvalResult] = Field(default_factory=list)
    total_elapsed_sec: float = Field(default=0.0, ge=0.0)
    total_cost_cny: float = Field(default=0.0, ge=0.0)


class BenchmarkRunSummary(BaseModel):
    """Root JSON contract saved at `benchmarks/reports/<run_id>/summary.json`."""

    schema_version: str = "1.0"
    run_id: str
    timestamp_iso: str
    git_sha: str = "unknown"
    providers: dict[str, str] = Field(default_factory=dict)
    overall_status: CheckStatus = CheckStatus.PASS
    cases: list[CaseEvalSummary] = Field(default_factory=list)
    top_anomalies: list[AnomalyItem] = Field(default_factory=list)
    total_elapsed_sec: float = Field(default=0.0, ge=0.0)
    total_cost_cny: float = Field(default=0.0, ge=0.0)
