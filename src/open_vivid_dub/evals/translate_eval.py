"""Atom 04 (`translate`) evaluator: CPS timing, glossary, chrF, and cross-family GEMBA-MQM."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

from open_vivid_dub.config import Settings, get_settings
from open_vivid_dub.lang import LANGUAGE_DISPLAY_NAMES, is_cjk_lang, normalize_lang_code
from open_vivid_dub.providers.translators import glossary_term_matches_source
from open_vivid_dub.schemas import (
    AnomalyItem,
    AtomEvalResult,
    CheckStatus,
    MetricItem,
    TranslatedDoc,
)

# Typical comfortable spoken characters-per-second budgets per target language
_TARGET_CPS_BUDGET = {
    "en": 15.5,  # ~150-165 words/min spoken English
    "zh": 4.8,
}
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_LONG_EN_CLAUSE_RE = re.compile(r"(?:[A-Za-z][A-Za-z'-]*\s+){4,}[A-Za-z][A-Za-z'-]*")


def _char_ngrams(text: str, n: int) -> Counter[str]:
    clean = re.sub(r"\s+", "", text.lower())
    if len(clean) < n:
        return Counter()
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


def compute_chrf(hypothesis: str, reference: str, *, max_n: int = 6, beta: float = 2.0) -> float:
    """Compute corpus-level chrF score in [0, 100] (character n-gram F-score)."""
    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_n + 1):
        h_ng = _char_ngrams(hypothesis, n)
        r_ng = _char_ngrams(reference, n)
        if not r_ng:
            continue
        overlap = sum((h_ng & r_ng).values())
        h_tot = sum(h_ng.values())
        r_tot = sum(r_ng.values())
        precisions.append(overlap / h_tot if h_tot > 0 else 0.0)
        recalls.append(overlap / r_tot if r_tot > 0 else 0.0)
    if not recalls:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0
    b2 = beta * beta
    return float(100.0 * (1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r))


def run_gemba_mqm_judge(
    doc: TranslatedDoc,
    *,
    category: str = "knowledge",
    settings: Settings | None = None,
    judge_model: str | None = None,
) -> dict[str, object]:
    """Run cross-family GEMBA-MQM LLM-as-a-Judge via OpenAI-compatible chat completions."""
    cfg = settings or get_settings()
    api_key = cfg.llm_api_key
    model = judge_model or cfg.judge_llm_model or cfg.llm_model
    if not api_key:
        raise RuntimeError("OVD_LLM_API_KEY is not configured for GEMBA-MQM judge.")

    src_l = normalize_lang_code(doc.source_lang, default="zh")
    tgt_l = normalize_lang_code(doc.target_lang, default="en")
    src_key = src_l if src_l != tgt_l else "source"
    tgt_key = tgt_l if src_l != tgt_l else "target"
    pairs = [
        {
            "id": s.segment_id,
            "duration_sec": round(s.target_duration_sec, 2),
            src_key: s.source_text,
            tgt_key: s.translated_text,
        }
        for s in doc.segments[:40]
    ]
    src_name = LANGUAGE_DISPLAY_NAMES.get(src_l, doc.source_lang)
    tgt_name = LANGUAGE_DISPLAY_NAMES.get(tgt_l, doc.target_lang)
    if src_l == "zh" and tgt_l != "zh":
        extra_rule = (
            f"Standard Pinyin romanization of Chinese person/place names "
            f"is correct and expected for {tgt_name} dubbing. "
        )
    elif tgt_l == "zh":
        extra_rule = (
            "Natural spoken Mainland Mandarin phrasing is expected; standard acronyms or "
            "brands (like AI, LLM, API, OpenAI) are acceptable when natural in spoken Chinese. "
        )
    else:
        extra_rule = ""

    system_prompt = (
        f"You are an expert audiovisual localization MQM judge evaluating {src_name}-to-{tgt_name} "
        f"video dubbing scripts (genre: {category}). Score strictly on 0-100 MQM scale "
        "considering: accuracy, idiomatic spoken flow, emotional/dramatic tone retention, "
        f"and dubbing duration fit. {extra_rule}Return ONLY valid compact JSON (no prose, "
        "at most 5 brief errors <= 15 words each) with keys: "
        '`{"mqm_score": float, "accuracy": float, "colloquialism": float, '
        '"tone_retention": float, "dubbing_fit": float, '
        '"errors": [{"segment_id": str, "severity": "major"|"minor", "reason": str}]}`.'
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(pairs, ensure_ascii=False)},
            ],
            "temperature": 0.1,
            "max_tokens": 2400,
        }
    ).encode("utf-8")

    url = f"{cfg.llm_base_url.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "OpenVividDub/0.1",
        },
        method="POST",
    )
    parsed: dict[str, object] | None = None
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            choices = raw["choices"]
            content = (choices[0]["message"].get("content") or "").strip()
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", content, re.S)
            json_str = fence_match.group(1) if fence_match else content
            if not json_str.startswith("{"):
                i0, i1 = json_str.find("{"), json_str.rfind("}")
                if i0 != -1 and i1 > i0:
                    json_str = json_str[i0 : i1 + 1]
            parsed = json.loads(json_str)
            break
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(2.0 * attempt)
                continue
            raise
    if parsed is None:
        raise RuntimeError(f"GEMBA-MQM judge failed: {last_err}")

    parsed["judge_model"] = model
    return parsed


def evaluate_translate(
    doc: TranslatedDoc,
    *,
    case_id: str = "ad_hoc",
    category: str = "knowledge",
    glossary: dict[str, str] | None = None,
    gt_translation_path: Path | None = None,
    max_cps_ratio: float = 1.25,
    min_mqm_score: float = 82.0,
    enable_llm_judge: bool = False,
    settings: Settings | None = None,
) -> AtomEvalResult:
    """Evaluate Atom 04 timing/CPS, glossary compliance, chrF vs reference, & optional GEMBA-MQM."""
    metrics: list[MetricItem] = []
    anomalies: list[AnomalyItem] = []
    used_gt = False

    src_l = normalize_lang_code(doc.source_lang, default="zh")
    tgt_l = normalize_lang_code(doc.target_lang, default="en")
    cps_budget = _TARGET_CPS_BUDGET.get(tgt_l, 15.5)
    speed_ratios: list[float] = []
    over_limit = 0
    untranslated_cnt = 0
    empty_cnt = 0

    for seg in doc.segments:
        txt = seg.translated_text.strip()
        if not txt:
            empty_cnt += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="translate",
                    location=seg.segment_id,
                    reason="Empty translation text.",
                    severity=CheckStatus.FAIL,
                )
            )
            continue
        if not is_cjk_lang(tgt_l) and _CJK_RE.search(txt):
            untranslated_cnt += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="translate",
                    location=seg.segment_id,
                    reason=f"Residual Chinese characters in target text: {txt[:40]}",
                    severity=CheckStatus.WARN,
                )
            )
        elif tgt_l == "zh" and src_l != "zh":
            cjk_cnt = len(_CJK_RE.findall(txt))
            latin_words = _LATIN_WORD_RE.findall(txt)
            long_clauses = _LONG_EN_CLAUSE_RE.findall(txt)
            same_as_src = (
                len(latin_words) >= 2
                and txt.lower() == seg.source_text.strip().lower()
                and len(txt) >= 8
            )
            if (cjk_cnt == 0 and (len(latin_words) >= 3 or same_as_src)) or long_clauses:
                untranslated_cnt += 1
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="translate",
                        location=seg.segment_id,
                        reason=f"Untranslated English text in Chinese target: {txt[:40]}",
                        severity=CheckStatus.WARN,
                    )
                )
        cps = len(txt) / max(0.3, seg.target_duration_sec)
        ratio = cps / cps_budget
        speed_ratios.append(ratio)
        if ratio > max_cps_ratio:
            over_limit += 1
            anomalies.append(
                AnomalyItem(
                    case_id=case_id,
                    atom="translate",
                    location=f"{seg.segment_id} ({seg.start_sec:.1f}s-{seg.end_sec:.1f}s)",
                    reason=(
                        f"Translation too long for dubbing window: "
                        f"speed ratio {ratio:.2f}x > {max_cps_ratio:.2f}x ({txt[:50]})"
                    ),
                    severity=CheckStatus.WARN,
                )
            )

    n_segs = max(1, len(doc.segments))
    max_ratio = round(max(speed_ratios, default=0.0), 3)
    over_ratio = round(over_limit / n_segs, 4)
    metrics.append(
        MetricItem(
            name="max_speed_ratio",
            value=max_ratio,
            unit="x",
            threshold=f"<= {max_cps_ratio}x",
            higher_is_better=False,
            status=CheckStatus.PASS if max_ratio <= max_cps_ratio else CheckStatus.WARN,
        )
    )
    metrics.append(
        MetricItem(
            name="over_speed_segment_ratio",
            value=over_ratio,
            threshold="== 0.0",
            higher_is_better=False,
            status=CheckStatus.PASS if over_limit == 0 else CheckStatus.WARN,
        )
    )
    metrics.append(
        MetricItem(
            name="empty_or_untranslated_count",
            value=empty_cnt + untranslated_cnt,
            threshold="== 0",
            higher_is_better=False,
            status=(
                CheckStatus.FAIL
                if empty_cnt > 0
                else (CheckStatus.WARN if untranslated_cnt > 0 else CheckStatus.PASS)
            ),
        )
    )

    # Glossary term hit rate
    effective_glossary = glossary or doc.glossary
    if effective_glossary:
        hits = 0
        applicable = 0
        for seg in doc.segments:
            for src_term, tgt_term in effective_glossary.items():
                if glossary_term_matches_source(src_term, seg.source_text):
                    applicable += 1
                    if tgt_term.lower() in seg.translated_text.lower():
                        hits += 1
                    else:
                        anomalies.append(
                            AnomalyItem(
                                case_id=case_id,
                                atom="translate",
                                location=seg.segment_id,
                                reason=f"Missed glossary term '{src_term}' -> '{tgt_term}'",
                                severity=CheckStatus.WARN,
                            )
                        )
        if applicable > 0:
            hit_rate = round(hits / applicable, 4)
            metrics.append(
                MetricItem(
                    name="glossary_hit_rate",
                    value=hit_rate,
                    threshold="== 1.0",
                    higher_is_better=True,
                    status=CheckStatus.PASS if hits == applicable else CheckStatus.WARN,
                )
            )

    # Optional reference chrF against human translation_en.json
    if gt_translation_path is not None and gt_translation_path.exists():
        gt_doc = TranslatedDoc.model_validate_json(gt_translation_path.read_text(encoding="utf-8"))
        gt_by_id = {
            s.segment_id: s.translated_text for s in gt_doc.segments if s.translated_text.strip()
        }
        matched_pairs = [
            (s.translated_text, gt_by_id[s.segment_id])
            for s in doc.segments
            if s.segment_id in gt_by_id
        ]
        if matched_pairs:
            used_gt = True
            hyp_all = " ".join(h for h, _ in matched_pairs)
            ref_all = " ".join(r for _, r in matched_pairs)
            chrf = round(compute_chrf(hyp_all, ref_all), 2)
            metrics.append(
                MetricItem(
                    name="chrf_vs_human_ref",
                    value=chrf,
                    threshold=">= 45.0",
                    higher_is_better=True,
                    status=CheckStatus.PASS if chrf >= 45.0 else CheckStatus.WARN,
                )
            )

    # Optional cross-family GEMBA-MQM LLM Judge
    if enable_llm_judge and doc.segments:
        judge = run_gemba_mqm_judge(doc, category=category, settings=settings)
        mqm = round(float(judge.get("mqm_score", 0.0)), 1)
        mqm_status = (
            CheckStatus.PASS
            if mqm >= min_mqm_score
            else (CheckStatus.WARN if mqm >= min_mqm_score - 10.0 else CheckStatus.FAIL)
        )
        metrics.append(
            MetricItem(
                name="gemba_mqm_score",
                value=mqm,
                threshold=f">= {min_mqm_score}",
                higher_is_better=True,
                status=mqm_status,
                note=f"judge={judge.get('judge_model')}",
            )
        )
        for err in judge.get("errors", []) or []:
            if isinstance(err, dict):
                sev = (
                    CheckStatus.FAIL
                    if str(err.get("severity", "")).lower() == "major"
                    else CheckStatus.WARN
                )
                anomalies.append(
                    AnomalyItem(
                        case_id=case_id,
                        atom="translate",
                        location=str(err.get("segment_id", "unknown")),
                        reason=f"[MQM] {err.get('reason', '')}",
                        severity=sev,
                    )
                )

    statuses = [m.status for m in metrics]
    overall = (
        CheckStatus.FAIL
        if CheckStatus.FAIL in statuses
        else (CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.PASS)
    )
    return AtomEvalResult(
        atom="translate",
        provider=f"{doc.provider}:{doc.model}",
        status=overall,
        used_ground_truth=used_gt,
        metrics=metrics,
        anomalies=anomalies,
        elapsed_sec=doc.elapsed_sec,
        estimated_cost_cny=doc.estimated_cost_cny,
    )
