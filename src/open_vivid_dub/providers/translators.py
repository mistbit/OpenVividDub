"""Pluggable context- & duration-aware spoken dubbing translation providers (Atom 04)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from open_vivid_dub.config import Settings, get_settings
from open_vivid_dub.lang import (
    SPOKEN_LANGUAGE_NAMES,
    is_cjk_lang,
    normalize_lang_code,
    validate_supported_lang,
)
from open_vivid_dub.providers.base import BaseTranslator, ProviderRegistry
from open_vivid_dub.schemas import Segment, TranscriptDoc, TranslatedDoc, TranslatedSegment

# Comfortable spoken characters-per-second budgets (mirrors `evals/translate_eval.py`)
TARGET_CPS_BUDGET: dict[str, float] = {
    "en": 15.5,  # ~150-165 words/min spoken English
    "zh": 4.8,
}

_LANGUAGE_NAMES = SPOKEN_LANGUAGE_NAMES

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_UNSPEAKABLE_SLASH_RE = re.compile(r"\b[A-Za-z]{2,}\s*/\s*[A-Za-z]{2,}\b")
_CJK_SLASH_RE = re.compile(r"[\u4e00-\u9fff]+\s*/\s*[\u4e00-\u9fff]+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_LONG_EN_CLAUSE_RE = re.compile(r"(?:[A-Za-z][A-Za-z'-]*\s+){4,}[A-Za-z][A-Za-z'-]*")
_PAREN_NOTE_RE = re.compile(r"\s*[\(\[（][^)\]）]*[\)\]）]")
_WORD_SLASH_ALT_RE = re.compile(r"(?<!\d)([A-Za-z][A-Za-z'-]*)\s*/\s*[A-Za-z][A-Za-z'-]*")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\[{].*[\]}])\s*```", re.S)

# Approximate CNY per 1M tokens for DeepSeek-V3/V4 Flash class models (used for cost telemetry)
_DEFAULT_INPUT_CNY_PER_1M = 1.0
_DEFAULT_OUTPUT_CNY_PER_1M = 2.0


@dataclass(slots=True)
class GlobalTranslationContext:
    """Global story/topic context, speaker personas, and extracted glossary from Step 1."""

    summary: str = ""
    style_guide: str = ""
    speaker_profiles: dict[str, str] = field(default_factory=dict)
    glossary: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class SegmentViolation:
    """Deterministic dubbing constraint violation detected prior to Step 3 rewrite."""

    segment_id: str
    reasons: list[str]
    max_chars: int
    required_terms: dict[str, str]


def extract_json_payload(raw_text: str) -> Any:
    """Parse JSON robustly from LLM output (handles `<think>` blocks and markdown fences)."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    candidate = fence.group(1).strip() if fence else cleaned
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback: locate outermost JSON object or array
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i0 = candidate.find(open_ch)
            i1 = candidate.rfind(close_ch)
            if i0 != -1 and i1 > i0:
                try:
                    return json.loads(candidate[i0 : i1 + 1])
                except json.JSONDecodeError:
                    continue
        raise


def glossary_term_matches_source(term: str, source_text: str) -> bool:
    """Match glossary term against source text (case-insensitive boundary match for Latin)."""
    if not term or not source_text:
        return False
    if _CJK_RE.search(term):
        return term in source_text
    prefix = r"(?<![A-Za-z0-9])" if term[0].isascii() and term[0].isalnum() else ""
    suffix = r"(?![A-Za-z0-9])" if term[-1].isascii() and term[-1].isalnum() else ""
    pattern = f"{prefix}{re.escape(term)}{suffix}"
    return re.search(pattern, source_text, flags=re.IGNORECASE) is not None


def compute_segment_timing(
    text: str,
    target_duration_sec: float,
    *,
    target_lang: str = "en",
) -> tuple[float, float]:
    """Return `(estimated_cps, estimated_speed_ratio)` using the Atom 04 dubbing budget."""
    norm_tgt = normalize_lang_code(target_lang, default="en")
    budget = TARGET_CPS_BUDGET.get(norm_tgt, 15.5)
    eff_dur = max(0.3, float(target_duration_sec))
    cps = len(text.strip()) / eff_dur
    ratio = cps / budget
    return round(cps, 2), round(ratio, 3)


def max_allowed_chars(
    target_duration_sec: float,
    *,
    target_lang: str = "en",
    max_speed_ratio: float = 1.15,
) -> int:
    """Compute target character cap for a dubbing window."""
    norm_tgt = normalize_lang_code(target_lang, default="en")
    budget = TARGET_CPS_BUDGET.get(norm_tgt, 15.5)
    eff_dur = max(0.3, float(target_duration_sec))
    floor_chars = 6 if is_cjk_lang(norm_tgt) else 8
    return max(floor_chars, int(eff_dur * budget * max_speed_ratio))


def sanitize_glossary_value(value: str) -> str:
    """Clean auto-extracted glossary terms so they are single speakable dubbing phrases."""
    cleaned = _PAREN_NOTE_RE.sub("", value).strip()
    if " / " in cleaned:
        parts = [p.strip() for p in cleaned.split(" / ") if p.strip()]
        if parts:
            cleaned = parts[0]
    while _WORD_SLASH_ALT_RE.search(cleaned):
        cleaned = _WORD_SLASH_ALT_RE.sub(r"\1", cleaned)
    if "/" in cleaned:
        parts = [p.strip() for p in cleaned.split("/") if p.strip()]
        if parts and not any(p.isdigit() for p in parts):
            cleaned = parts[0]
    return re.sub(r"\s+", " ", cleaned).strip(" \"'")


def audit_translated_segments(
    segments: list[TranslatedSegment],
    *,
    source_lang: str = "zh",
    target_lang: str = "en",
    glossary: dict[str, str] | None = None,
    max_cps_ratio: float = 1.20,
    target_speed_ratio: float | None = None,
) -> list[SegmentViolation]:
    """Deterministically detect empty lines, untranslated text, slashes, glossary misses, & CPS."""
    violations: list[SegmentViolation] = []
    src_l = normalize_lang_code(source_lang, default="zh")
    tgt_l = normalize_lang_code(target_lang, default="en")
    eff_glossary = glossary or {}
    eff_target_ratio = (
        target_speed_ratio if target_speed_ratio is not None else max(0.95, max_cps_ratio - 0.08)
    )
    for seg in segments:
        txt = seg.translated_text.strip()
        reasons: list[str] = []
        max_chars = max_allowed_chars(
            seg.target_duration_sec,
            target_lang=tgt_l,
            max_speed_ratio=eff_target_ratio,
        )
        req_terms = {
            src: tgt
            for src, tgt in eff_glossary.items()
            if glossary_term_matches_source(src, seg.source_text)
        }

        if not txt:
            reasons.append("Translation is empty; provide a concise spoken translation.")
        else:
            if not is_cjk_lang(tgt_l) and _CJK_RE.search(txt):
                bad_cjk = ", ".join(dict.fromkeys(_CJK_RUN_RE.findall(txt)))
                reasons.append(
                    f"Contains residual Chinese characters ({bad_cjk}); romanize Chinese "
                    "person/place names to standard capitalized Pinyin without tone marks "
                    "or translate fully — ZERO Chinese characters allowed."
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
                    snippet = (
                        ", ".join(dict.fromkeys(c.strip() for c in long_clauses))
                        if long_clauses
                        else txt[:40]
                    )
                    reasons.append(
                        f"Contains untranslated English text ({snippet}); translate fully into "
                        "natural spoken Simplified Chinese (only retain standard acronyms/brands "
                        "like AI, LLM, API when natural)."
                    )
            slash_hits = _UNSPEAKABLE_SLASH_RE.findall(txt) + _CJK_SLASH_RE.findall(txt)
            if slash_hits:
                joined = ", ".join(dict.fromkeys(slash_hits))
                reasons.append(
                    f"Contains unspeakable slash alternative ({joined}); pick ONE natural "
                    "spoken word or phrase with no slashes."
                )
            for src_term, tgt_term in req_terms.items():
                if tgt_term.lower() not in txt.lower():
                    reasons.append(f"Must include glossary term '{tgt_term}' for '{src_term}'.")
            _, ratio = compute_segment_timing(txt, seg.target_duration_sec, target_lang=tgt_l)
            if ratio > max_cps_ratio:
                cut_chars = max(1, len(txt) - max_chars)
                if tgt_l == "zh":
                    reasons.append(
                        f"Too long for {seg.target_duration_sec:.2f}s dubbing window "
                        f"({len(txt)} chars, {ratio:.2f}x > {max_cps_ratio:.2f}x); "
                        f"MUST cut at least {cut_chars} chars to <= {max_chars} chars using "
                        "concise everyday spoken Mandarin while keeping core meaning."
                    )
                else:
                    reasons.append(
                        f"Too long for {seg.target_duration_sec:.2f}s dubbing window "
                        f"({len(txt)} chars, {ratio:.2f}x > {max_cps_ratio:.2f}x); "
                        f"MUST cut at least {cut_chars} chars to <= {max_chars} chars using "
                        "tighter everyday spoken phrasing while keeping core meaning."
                    )

        if reasons:
            violations.append(
                SegmentViolation(
                    segment_id=seg.segment_id,
                    reasons=reasons,
                    max_chars=max_chars,
                    required_terms=req_terms,
                )
            )
    return violations


class OpenAICompatTranslator(BaseTranslator):
    """3-step context- & duration-aware dubbing translator via OpenAI-compatible chat API."""

    def __init__(
        self,
        *,
        provider_name: str = "openai_compat",
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        batch_size: int = 15,
        max_cps_ratio: float = 1.20,
        max_rewrite_rounds: int = 3,
        temperature: float = 0.25,
        timeout_sec: float = 90.0,
        settings: Settings | None = None,
        chat_fn: Any | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.name = provider_name
        self.base_url = (base_url or cfg.llm_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else cfg.llm_api_key
        self.model = model or cfg.llm_model
        self.batch_size = max(1, batch_size)
        self.max_cps_ratio = max_cps_ratio
        self.max_rewrite_rounds = max(0, max_rewrite_rounds)
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self._chat_fn = chat_fn
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError("OVD_LLM_API_KEY is not configured. Set OVD_LLM_API_KEY in `.env`.")
        try:
            from openai import OpenAI  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "openai package is not installed. Run `uv sync --extra translate`."
            ) from exc
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout_sec,
            max_retries=2,
        )
        return self._client

    def _call_chat(
        self,
        system_prompt: str,
        user_content: str,
        *,
        temperature: float | None = None,
        max_tokens: int = 4096,
    ) -> tuple[str, int, int]:
        """Execute one chat completion returning `(content, prompt_tokens, completion_tokens)`."""
        if self._chat_fn is not None:
            out = self._chat_fn(system_prompt, user_content)
            if isinstance(out, tuple):
                return str(out[0]), int(out[1]), int(out[2])
            return str(out), 0, 0

        client = self._ensure_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        content = (getattr(msg, "content", None) or "").strip()
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return content, p_tok, c_tok

    def _extract_global_context(
        self,
        segments: list[Segment],
        *,
        source_lang: str,
        target_lang: str,
        category: str,
        user_glossary: dict[str, str],
    ) -> tuple[GlobalTranslationContext, int, int]:
        """Step 1: Analyze full transcript to build synopsis, speaker personas, and glossary."""
        if not segments:
            return GlobalTranslationContext(glossary=dict(user_glossary)), 0, 0

        # Sample up to 60 lines evenly if transcript is very long
        step = max(1, len(segments) // 60)
        sample_lines = [
            f"[{s.segment_id} | {s.speaker_id}] {s.text}" for s in segments[::step][:60]
        ]
        src_l = normalize_lang_code(source_lang, default="zh")
        tgt_l = normalize_lang_code(target_lang, default="en")
        target_name = SPOKEN_LANGUAGE_NAMES.get(tgt_l, target_lang)
        style_rule = (
            "- Make `style_guide` actionable for spoken voice acting "
            "(natural spoken Mandarin phrasing, pacing, register, and tone).\n"
            if tgt_l == "zh"
            else "- Make `style_guide` actionable for spoken voice acting "
            "(contractions, pacing, tone).\n"
        )
        if src_l == "zh" and tgt_l != "zh":
            glossary_rule = (
                "- Put ONLY proper nouns, Chinese person/place names (romanized to standard "
                "capitalized Pinyin without tone marks), brand names, or specialized "
                "domain terms (at most 10 entries) into `glossary`. Do NOT add generic everyday "
                "words or full clauses.\n"
            )
        elif tgt_l == "zh":
            glossary_rule = (
                "- Put ONLY proper nouns, foreign person/place/brand names (using standard "
                "Mainland Chinese translations, or widely accepted tech/brand names like "
                "OpenAI, iPhone, AI, LLM), or specialized domain terms (at most 10 entries) "
                "into `glossary`. Do NOT add generic everyday words or full clauses.\n"
            )
        else:
            glossary_rule = (
                "- Put ONLY proper nouns, person/place/brand names, or specialized "
                "domain terms (at most 10 entries) into `glossary`. Do NOT add generic everyday "
                "words or full clauses.\n"
            )

        system_prompt = (
            "You are a senior audiovisual localization director preparing a dubbing bible "
            f"for {src_l} -> {target_name} video dubbing (genre: {category}). "
            "Analyze the script and return ONLY valid JSON with keys:\n"
            '{"summary": str, "style_guide": str, '
            '"speaker_profiles": {"SPEAKER_00": str, ...}, '
            '"glossary": {"source_term": "target_term", ...}}\n'
            "Rules:\n"
            "- Keep `summary` to 2 concise sentences.\n"
            f"{style_rule}"
            f"{glossary_rule}"
            "- Every glossary target value MUST be ONE single concise speakable term—NEVER "
            "include slashes (like 'rich/powerful' or '富裕/有权势'), 'or', or parenthetical "
            "notes.\n"
            "- Strictly preserve any user-provided glossary entries."
        )
        payload = {
            "genre": category,
            "user_glossary": user_glossary,
            "script_excerpt": sample_lines,
        }
        raw, pt, ct = self._call_chat(
            system_prompt,
            json.dumps(payload, ensure_ascii=False),
            temperature=0.1,
            max_tokens=1200,
        )
        try:
            parsed = extract_json_payload(raw)
        except Exception:
            return GlobalTranslationContext(glossary=dict(user_glossary)), pt, ct

        auto_gloss = parsed.get("glossary") if isinstance(parsed, dict) else {}
        max_src_len = 16 if is_cjk_lang(src_l) else 40
        max_tgt_len = 24 if is_cjk_lang(tgt_l) else 48
        merged_glossary: dict[str, str] = {}
        if isinstance(auto_gloss, dict):
            for k, v in auto_gloss.items():
                ks = str(k).strip()
                vs = sanitize_glossary_value(str(v))
                if (
                    ks
                    and vs
                    and len(ks) <= max_src_len
                    and len(vs) <= max_tgt_len
                    and not (not is_cjk_lang(tgt_l) and _CJK_RE.search(vs))
                ):
                    merged_glossary[ks] = vs
        # User glossary ALWAYS overrides auto-extracted entries
        merged_glossary.update(user_glossary)

        profiles_raw = parsed.get("speaker_profiles") if isinstance(parsed, dict) else {}
        profiles = (
            {str(k): str(v) for k, v in profiles_raw.items()}
            if isinstance(profiles_raw, dict)
            else {}
        )
        ctx = GlobalTranslationContext(
            summary=str(parsed.get("summary", "")) if isinstance(parsed, dict) else "",
            style_guide=str(parsed.get("style_guide", "")) if isinstance(parsed, dict) else "",
            speaker_profiles=profiles,
            glossary=merged_glossary,
        )
        return ctx, pt, ct

    def _translate_batch(
        self,
        batch: list[Segment],
        *,
        prev_context: list[dict[str, str]],
        next_context: list[dict[str, str]],
        ctx: GlobalTranslationContext,
        source_lang: str,
        target_lang: str,
        category: str,
    ) -> tuple[dict[str, str], int, int]:
        """Step 2: Context-windowed, duration-budgeted spoken translation for one batch."""
        src_l = normalize_lang_code(source_lang, default="zh")
        tgt_l = normalize_lang_code(target_lang, default="en")
        target_name = SPOKEN_LANGUAGE_NAMES.get(tgt_l, target_lang)

        if tgt_l == "zh":
            genre_hint = (
                "Short drama / film dialogue: prioritize punchy, emotional, natural spoken "
                "Mainland Mandarin delivery with vivid colloquial phrasing, dramatic rhythm, "
                "and character voice—zero stiff textbook translationese."
                if category == "drama"
                else (
                    "Knowledge / explainer narration: prioritize clear, engaging, fluent spoken "
                    "Mainland Mandarin delivery (like top Chinese science/tech creators)—accurate "
                    "facts, smooth cadence, natural everyday phrasing, zero stiff translationese."
                )
            )
        else:
            genre_hint = (
                "Short drama / film dialogue: prioritize punchy, emotional, natural spoken "
                "delivery with everyday contractions (don't, can't, it's, I'm), dramatic rhythm, "
                "and character voice—avoid stiff textbook or literal phrasing."
                if category == "drama"
                else (
                    "Knowledge / explainer narration: prioritize clear, engaging, fluent spoken "
                    "delivery (like TED or top YouTube explainers)—accurate facts, smooth cadence, "
                    "natural contractions, zero stiff translationese."
                )
            )

        target_ratio = max(0.95, self.max_cps_ratio - 0.10)
        items_payload = []
        for seg in batch:
            dur = round(max(0.3, seg.duration_sec), 2)
            char_cap = max_allowed_chars(dur, target_lang=tgt_l, max_speed_ratio=target_ratio)
            req_terms = {
                src: tgt
                for src, tgt in ctx.glossary.items()
                if glossary_term_matches_source(src, seg.text)
            }
            entry: dict[str, Any] = {
                "segment_id": seg.segment_id,
                "speaker_id": seg.speaker_id,
                "duration_sec": dur,
                "max_chars": char_cap,
                "source_text": seg.text,
            }
            if seg.emotion:
                entry["emotion"] = seg.emotion
            if req_terms:
                entry["required_terms"] = req_terms
            items_payload.append(entry)

        if tgt_l == "zh":
            rules_block = (
                "1. Spoken dubbing fit: keep EACH line natural to speak aloud in Mandarin within "
                "`duration_sec` and strictly <= `max_chars` Simplified Chinese characters "
                "(trim filler words, use concise natural Chinese phrasing, keep standard Arabic "
                "digits for years and numbers >= 10 like '1767' or '30', "
                "never drop core meaning).\n"
                "2. Exact subjects & tone: preserve who does what, tense/aspect, and speaker "
                "attitude faithfully using natural Chinese pronouns and discourse flow.\n"
                f"3. ASR typo resilience: silently fix obvious {src_l} ASR transcription errors "
                "or split words using surrounding context.\n"
                "4. Glossary & natural Chinese: if `required_terms` is provided on an item, use "
                "the exact target term(s) verbatim. Translate completely into Simplified Chinese—"
                "only retain universally spoken acronyms or brand names (like AI, LLM, API, "
                "OpenAI, iPhone) when natural in spoken Chinese; NEVER leave untranslated "
                "English clauses.\n"
                "5. Clean speakable script: output ONLY spoken Simplified Chinese dialogue—no "
                "slashes (like '富裕/有权势'), no translator notes, no brackets or parentheses.\n"
            )
        elif src_l == "zh":
            rules_block = (
                "1. Spoken dubbing fit: keep EACH line natural to speak aloud within "
                "`duration_sec` and strictly <= `max_chars` characters (trim filler words, use "
                "natural contractions, keep standard Arabic digits for years and numbers >= 10 "
                "like '1767' or '30', never drop core meaning).\n"
                "2. Exact subjects & pronouns: preserve who does what—in Chinese subjectless "
                "(pro-drop) clauses, infer the omitted subject strictly from the paired clause "
                "and surrounding context (never swap 'he'/'she' for 'you').\n"
                "3. ASR typo resilience: silently fix obvious Chinese ASR homophones "
                "using context.\n"
                "4. Glossary & Chinese names: if `required_terms` is provided on an item, use the "
                "exact target term(s) verbatim. Romanize ALL Chinese person/place/brand names into "
                "standard capitalized Pinyin without tone marks—NEVER leave any "
                "Chinese characters in the output.\n"
                "5. Clean speakable script: output ONLY spoken dialogue—no slashes (like "
                "'rich/powerful'), no notes, no brackets or parentheses.\n"
            )
        else:
            rules_block = (
                "1. Spoken dubbing fit: keep EACH line natural to speak aloud within "
                "`duration_sec` and strictly <= `max_chars` characters (trim filler words, use "
                "natural phrasing, keep standard Arabic digits for years and numbers >= 10 "
                "like '1767' or '30', never drop core meaning).\n"
                "2. Exact subjects & pronouns: preserve who does what faithfully from context.\n"
                f"3. ASR typo resilience: silently fix obvious {src_l} ASR typos using context.\n"
                "4. Glossary & target purity: if `required_terms` is provided on an item, use the "
                "exact target term(s) verbatim. Translate fully into the target language.\n"
                "5. Clean speakable script: output ONLY spoken dialogue—no slashes, no notes, "
                "no brackets or parentheses.\n"
            )

        system_prompt = (
            f"You are an elite audiovisual dubbing script adapter translating from {src_l} "
            f"to {target_name}.\n"
            f"Genre guidance: {genre_hint}\n"
            "CRITICAL RULES:\n"
            f"{rules_block}"
            "6. Return ONLY valid JSON in the exact shape:\n"
            '{"translations": [{"segment_id": "seg_0001", "text": "..."}, ...]}'
        )
        user_payload = {
            "summary": ctx.summary,
            "style_guide": ctx.style_guide,
            "speaker_profiles": ctx.speaker_profiles,
            "previous_lines_for_context": prev_context,
            "items_to_translate": items_payload,
            "upcoming_lines_for_context": next_context,
        }
        raw, pt, ct = self._call_chat(
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False),
            max_tokens=max(1200, len(batch) * 180),
        )
        parsed = extract_json_payload(raw)
        rows = parsed.get("translations", parsed) if isinstance(parsed, dict) else parsed
        result_map: dict[str, str] = {}
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get("segment_id"):
                    txt = str(row.get("text") or row.get("translated_text") or "").strip()
                    result_map[str(row["segment_id"])] = txt
        elif isinstance(rows, dict):
            for k, v in rows.items():
                result_map[str(k)] = str(v).strip()
        return result_map, pt, ct

    def _rewrite_violations(
        self,
        segments_by_id: dict[str, TranslatedSegment],
        violations: list[SegmentViolation],
        *,
        source_lang: str = "zh",
        target_lang: str,
        category: str,
        round_idx: int = 0,
    ) -> tuple[dict[str, str], int, int]:
        """Step 3: Surgical compression / fix rewrite for only violating segments."""
        src_l = normalize_lang_code(source_lang, default="zh")
        tgt_l = normalize_lang_code(target_lang, default="en")
        target_name = SPOKEN_LANGUAGE_NAMES.get(tgt_l, target_lang)
        items = []
        for v in violations:
            seg = segments_by_id[v.segment_id]
            cur_len = len(seg.translated_text)
            items.append(
                {
                    "segment_id": v.segment_id,
                    "source_text": seg.source_text,
                    "current_translation": seg.translated_text,
                    "current_chars": cur_len,
                    "duration_sec": round(seg.target_duration_sec, 2),
                    "target_max_chars": v.max_chars,
                    "must_cut_at_least_chars": max(0, cur_len - v.max_chars),
                    "required_terms": v.required_terms,
                    "issues_to_fix": v.reasons,
                }
            )
        if tgt_l == "zh":
            system_prompt = (
                f"You are an expert dubbing script editor refining {target_name} lines "
                f"(genre: {category}). Fix EVERY listed issue on each segment:\n"
                "- Length: when `must_cut_at_least_chars > 0`, you MUST aggressively rewrite the "
                "line so its TOTAL character count (including punctuation) is strictly "
                "<= `target_max_chars`! Cut filler words and tighten into concise everyday "
                "spoken Mandarin—NEVER drop key nouns, core concepts, or emotional punch.\n"
                "- Natural Simplified Chinese: translate any untranslated English clauses into "
                "natural spoken Simplified Chinese (keep standard acronyms/brands like AI, LLM, "
                "API only when natural).\n"
                "- Zero slashes: replace any slash alternative (like '富裕/有权势') with ONE "
                "natural spoken phrase.\n"
                "- Keep exact `required_terms` verbatim.\n"
                'Return ONLY valid JSON: {"translations": [{"segment_id": "...", "text": "..."}]}'
            )
        elif src_l == "zh":
            system_prompt = (
                f"You are an expert dubbing script editor refining {target_name} lines "
                f"(genre: {category}). Fix EVERY listed issue on each segment:\n"
                "- Length: when `must_cut_at_least_chars > 0`, you MUST aggressively rewrite the "
                "line so its TOTAL character count (including spaces and punctuation) is strictly "
                "<= `target_max_chars`! Cut filler words, tighten syntax, and use "
                "contractions—NEVER drop key nouns, core concepts, or emotional punch.\n"
                "- Zero Chinese: replace EVERY Chinese character—romanize Chinese person/place "
                "names into standard capitalized Pinyin without tone marks.\n"
                "- Zero slashes: replace any slash alternative (like 'rich/powerful') with ONE "
                "natural spoken phrase.\n"
                "- Keep exact `required_terms` verbatim.\n"
                'Return ONLY valid JSON: {"translations": [{"segment_id": "...", "text": "..."}]}'
            )
        else:
            system_prompt = (
                f"You are an expert dubbing script editor refining {target_name} lines "
                f"(genre: {category}). Fix EVERY listed issue on each segment:\n"
                "- Length: when `must_cut_at_least_chars > 0`, you MUST aggressively rewrite the "
                "line so its TOTAL character count (including spaces and punctuation) is strictly "
                "<= `target_max_chars`! Cut filler words and tighten phrasing—NEVER "
                "drop key nouns, core concepts, or emotional punch.\n"
                "- Target language purity: translate all source-language phrases into natural "
                f"{target_name}.\n"
                "- Zero slashes: replace any slash alternative with ONE natural spoken phrase.\n"
                "- Keep exact `required_terms` verbatim.\n"
                'Return ONLY valid JSON: {"translations": [{"segment_id": "...", "text": "..."}]}'
            )
        raw, pt, ct = self._call_chat(
            system_prompt,
            json.dumps({"items_to_fix": items}, ensure_ascii=False),
            temperature=min(0.4, 0.18 + 0.1 * round_idx),
            max_tokens=max(800, len(items) * 160),
        )
        parsed = extract_json_payload(raw)
        rows = parsed.get("translations", parsed) if isinstance(parsed, dict) else parsed
        fixed: dict[str, str] = {}
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get("segment_id"):
                    fixed[str(row["segment_id"])] = str(
                        row.get("text") or row.get("translated_text") or ""
                    ).strip()
        elif isinstance(rows, dict):
            for k, v in rows.items():
                fixed[str(k)] = str(v).strip()
        return fixed, pt, ct

    def translate(
        self,
        transcript: TranscriptDoc,
        *,
        target_lang: str = "en",
        glossary: dict[str, str] | None = None,
        category: Literal["knowledge", "drama", "mixed"] = "knowledge",
        max_cps_ratio: float | None = None,
    ) -> TranslatedDoc:
        t0 = time.perf_counter()
        norm_tgt = validate_supported_lang(target_lang, default="en")
        eff_max_ratio = max_cps_ratio if max_cps_ratio is not None else self.max_cps_ratio
        user_glossary = dict(glossary or {})
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # Step 1: Global context, speaker personas, and glossary extraction
        ctx, pt1, ct1 = self._extract_global_context(
            transcript.segments,
            source_lang=transcript.language,
            target_lang=norm_tgt,
            category=category,
            user_glossary=user_glossary,
        )
        total_prompt_tokens += pt1
        total_completion_tokens += ct1

        # Step 2: Rolling-context, duration-aware batch translation
        translated_segments: list[TranslatedSegment] = []
        segs = transcript.segments
        for start_i in range(0, len(segs), self.batch_size):
            batch = segs[start_i : start_i + self.batch_size]
            prev_ctx = [
                {
                    "segment_id": ts.segment_id,
                    "speaker_id": ts.speaker_id,
                    "source": ts.source_text,
                    "translated": ts.translated_text,
                }
                for ts in translated_segments[-3:]
            ]
            next_ctx = [
                {
                    "segment_id": ns.segment_id,
                    "speaker_id": ns.speaker_id,
                    "source": ns.text,
                }
                for ns in segs[start_i + self.batch_size : start_i + self.batch_size + 2]
            ]
            batch_map, pt2, ct2 = self._translate_batch(
                batch,
                prev_context=prev_ctx,
                next_context=next_ctx,
                ctx=ctx,
                source_lang=transcript.language,
                target_lang=norm_tgt,
                category=category,
            )
            total_prompt_tokens += pt2
            total_completion_tokens += ct2

            for seg in batch:
                txt = batch_map.get(seg.segment_id, "").strip()
                dur = max(0.3, seg.duration_sec)
                cps, ratio = compute_segment_timing(txt, dur, target_lang=norm_tgt)
                translated_segments.append(
                    TranslatedSegment(
                        segment_id=seg.segment_id,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        speaker_id=seg.speaker_id,
                        source_text=seg.text,
                        translated_text=txt,
                        emotion=seg.emotion,
                        target_duration_sec=round(dur, 4),
                        estimated_cps=cps,
                        estimated_speed_ratio=ratio,
                        rewrite_rounds=0,
                    )
                )

        # Step 3: Deterministic audit & targeted rewrite rounds for any violations
        for round_idx in range(self.max_rewrite_rounds):
            tighter_target = max(0.92, eff_max_ratio - 0.08 - 0.05 * round_idx)
            violations = audit_translated_segments(
                translated_segments,
                source_lang=transcript.language,
                target_lang=norm_tgt,
                glossary=ctx.glossary,
                max_cps_ratio=eff_max_ratio,
                target_speed_ratio=tighter_target,
            )
            if not violations:
                break
            by_id = {s.segment_id: s for s in translated_segments}
            fixed_map, pt3, ct3 = self._rewrite_violations(
                by_id,
                violations,
                source_lang=transcript.language,
                target_lang=norm_tgt,
                category=category,
                round_idx=round_idx,
            )
            total_prompt_tokens += pt3
            total_completion_tokens += ct3
            updated: list[TranslatedSegment] = []
            for seg in translated_segments:
                new_txt = fixed_map.get(seg.segment_id)
                if new_txt is not None and new_txt.strip():
                    clean_txt = new_txt.strip()
                    cps, ratio = compute_segment_timing(
                        clean_txt, seg.target_duration_sec, target_lang=norm_tgt
                    )
                    updated.append(
                        seg.model_copy(
                            update={
                                "translated_text": clean_txt,
                                "estimated_cps": cps,
                                "estimated_speed_ratio": ratio,
                                "rewrite_rounds": seg.rewrite_rounds + 1,
                            }
                        )
                    )
                else:
                    updated.append(seg)
            translated_segments = updated

        elapsed = round(time.perf_counter() - t0, 3)
        est_cost_cny = round(
            (total_prompt_tokens / 1_000_000.0) * _DEFAULT_INPUT_CNY_PER_1M
            + (total_completion_tokens / 1_000_000.0) * _DEFAULT_OUTPUT_CNY_PER_1M,
            4,
        )
        return TranslatedDoc(
            provider=self.name,
            model=self.model,
            source_lang=transcript.language,
            target_lang=norm_tgt,
            glossary=ctx.glossary,
            segments=translated_segments,
            elapsed_sec=elapsed,
            estimated_cost_cny=est_cost_cny,
        )


TRANSLATOR_REGISTRY: ProviderRegistry[BaseTranslator] = ProviderRegistry("translator")
for _name in ("openai_compat", "deepseek"):
    TRANSLATOR_REGISTRY.register(
        _name,
        lambda _n=_name, **kw: OpenAICompatTranslator(provider_name=_n, **kw),
    )
