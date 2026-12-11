"""Unit tests for Atom 04 (`translate`) 3-step pipeline, CPS audit, JSON parsing, & registry."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from open_vivid_dub.atoms.translate import translate, verify_translate
from open_vivid_dub.providers.translators import (
    TRANSLATOR_REGISTRY,
    OpenAICompatTranslator,
    audit_translated_segments,
    compute_segment_timing,
    extract_json_payload,
    sanitize_glossary_value,
)
from open_vivid_dub.schemas import CheckStatus, Segment, TranscriptDoc, TranslatedSegment


def test_translator_registry_and_no_circular_import() -> None:
    names = TRANSLATOR_REGISTRY.list_names()
    assert "openai_compat" in names
    assert "deepseek" in names
    assert "grok" not in names

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from open_vivid_dub.providers.translators import TRANSLATOR_REGISTRY",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_extract_json_payload_handles_think_tags_and_fences() -> None:
    raw = (
        "<think>Let me analyze the dubbing timing carefully...</think>\n"
        "```json\n"
        '{"translations": [{"segment_id": "seg_0001", "text": "Hold on!"}]}\n'
        "```"
    )
    parsed = extract_json_payload(raw)
    assert parsed["translations"][0]["text"] == "Hold on!"


def test_sanitize_glossary_value_removes_slashes_and_notes() -> None:
    assert sanitize_glossary_value("rich/powerful family") == "rich family"
    assert sanitize_glossary_value("wealthy family / elite clan") == "wealthy family"
    assert sanitize_glossary_value("Galápagos Islands (Ecuador)") == "Galápagos Islands"
    assert sanitize_glossary_value("24/7 support") == "24/7 support"


def test_audit_detects_over_speed_cjk_slashes_and_glossary_misses() -> None:
    segs = [
        TranslatedSegment(
            segment_id="seg_0001",
            start_sec=0.0,
            end_sec=2.0,
            speaker_id="SPEAKER_00",
            source_text="大模型流水线非常重要。",
            translated_text=(
                "This extremely verbose artificial intelligence workflow system is "
                "extraordinarily important for every single modern enterprise today."
            ),
            target_duration_sec=2.0,
        ),
        TranslatedSegment(
            segment_id="seg_0002",
            start_sec=2.0,
            end_sec=4.0,
            speaker_id="SPEAKER_00",
            source_text="你好世界",
            translated_text="Hello 世界",
            target_duration_sec=2.0,
        ),
        TranslatedSegment(
            segment_id="seg_0003",
            start_sec=4.0,
            end_sec=7.0,
            speaker_id="SPEAKER_00",
            source_text="豪门生活",
            translated_text="Some rich/powerful family.",
            target_duration_sec=3.0,
        ),
    ]
    violations = audit_translated_segments(
        segs,
        target_lang="en",
        glossary={"大模型": "LLM", "流水线": "pipeline"},
        max_cps_ratio=1.20,
    )
    assert len(violations) == 3
    assert any("LLM" in r for r in violations[0].reasons)
    assert any("pipeline" in r for r in violations[0].reasons)
    assert any("Too long" in r for r in violations[0].reasons)
    assert any("residual Chinese" in r and "世界" in r for r in violations[1].reasons)
    assert any("unspeakable slash" in r and "rich/powerful" in r for r in violations[2].reasons)


def test_three_step_translator_auto_rewrites_violations(tmp_path: Path) -> None:
    transcript = TranscriptDoc(
        provider="test",
        source_audio_path="vocals.wav",
        language="zh",
        duration_sec=6.0,
        segments=[
            Segment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=2.5,
                text="这套大模型流水线能大幅提升投入产出比。",
                speaker_id="SPEAKER_00",
            ),
            Segment(
                segment_id="seg_0002",
                start_sec=2.6,
                end_sec=5.5,
                text="我们马上开始实测验证。",
                speaker_id="SPEAKER_01",
            ),
        ],
        elapsed_sec=0.0,
    )

    calls: list[str] = []

    def _fake_chat(system_prompt: str, user_content: str) -> tuple[str, int, int]:
        calls.append(system_prompt[:40])
        if len(calls) == 1:
            # Step 1: global context extraction
            return (
                json.dumps(
                    {
                        "summary": "Tech explainer on LLM dubbing ROI.",
                        "style_guide": "Crisp, natural spoken American English.",
                        "speaker_profiles": {"SPEAKER_00": "Host", "SPEAKER_01": "Engineer"},
                        "glossary": {"实测": "live benchmark"},
                    }
                ),
                120,
                60,
            )
        if len(calls) == 2:
            # Step 2: intentionally return seg_0001 way too long & missing glossary term "ROI"
            return (
                json.dumps(
                    {
                        "translations": [
                            {
                                "segment_id": "seg_0001",
                                "text": (
                                    "This particular large language model pipeline is truly "
                                    "capable of dramatically boosting our overall business returns."
                                ),
                            },
                            {
                                "segment_id": "seg_0002",
                                "text": "Let's jump right into the live benchmark.",
                            },
                        ]
                    }
                ),
                200,
                90,
            )
        # Step 3: surgical compression + glossary repair for seg_0001
        return (
            json.dumps(
                {
                    "translations": [
                        {
                            "segment_id": "seg_0001",
                            "text": "This LLM pipeline seriously boosts ROI.",
                        }
                    ]
                }
            ),
            150,
            40,
        )

    tr = OpenAICompatTranslator(
        provider_name="openai_compat",
        model="fake-deepseek",
        max_cps_ratio=1.20,
        chat_fn=_fake_chat,
    )
    glossary = {"大模型": "LLM", "流水线": "pipeline", "投入产出比": "ROI"}
    doc = translate(
        transcript,
        tmp_path / "04_translate",
        target_lang="en",
        glossary=glossary,
        category="knowledge",
        translator_instance=tr,
    )

    assert len(calls) == 3  # Step 1 + Step 2 + Step 3 surgical rewrite
    assert (tmp_path / "04_translate" / "translation_en.json").exists()
    assert doc.segments[0].rewrite_rounds == 1
    assert doc.segments[1].rewrite_rounds == 0
    assert doc.glossary["大模型"] == "LLM"
    assert doc.glossary["实测"] == "live benchmark"

    cps, ratio = compute_segment_timing(doc.segments[0].translated_text, 2.5)
    assert cps > 0 and ratio <= 1.20

    ev = verify_translate(doc, glossary=glossary, max_cps_ratio=1.20, enable_llm_judge=False)
    assert ev.status == CheckStatus.PASS

    with pytest.raises(ValueError, match=r"Only Chinese \('zh'\) and English \('en'\)"):
        translate(transcript, target_lang="ja", translator_instance=tr)

    # Also accept a persisted translation_<lang>.json Path consistently with other verify_* helpers
    ev_path = verify_translate(
        tmp_path / "04_translate" / "translation_en.json",
        glossary=glossary,
        max_cps_ratio=1.20,
        enable_llm_judge=False,
    )
    assert ev_path.status == CheckStatus.PASS


def test_audit_en_to_zh_flags_untranslated_and_allows_acronyms() -> None:
    segs = [
        TranslatedSegment(
            segment_id="seg_0001",
            start_sec=0.0,
            end_sec=3.0,
            speaker_id="SPEAKER_00",
            source_text="This AI model is fast.",
            translated_text="这个 AI 模型非常快。",
            target_duration_sec=3.0,
        ),
        TranslatedSegment(
            segment_id="seg_0002",
            start_sec=3.0,
            end_sec=6.0,
            speaker_id="SPEAKER_00",
            source_text="Welcome back to this video.",
            translated_text="Welcome back to this video.",
            target_duration_sec=3.0,
        ),
        TranslatedSegment(
            segment_id="seg_0003",
            start_sec=6.0,
            end_sec=9.0,
            speaker_id="SPEAKER_00",
            source_text="A wealthy family.",
            translated_text="一个富裕/有权势的家庭。",
            target_duration_sec=3.0,
        ),
    ]
    violations = audit_translated_segments(
        segs,
        source_lang="en",
        target_lang="zh",
        glossary={"ai model": "AI 模型"},
        max_cps_ratio=1.20,
    )
    assert [v.segment_id for v in violations] == ["seg_0002", "seg_0003"]
    assert any("untranslated English" in r for r in violations[0].reasons)
    assert any("unspeakable slash" in r and "富裕/有权势" in r for r in violations[1].reasons)


def test_three_step_translator_en_to_zh_prompts_glossary_and_rewrite(tmp_path: Path) -> None:
    transcript = TranscriptDoc(
        provider="test",
        source_audio_path="vocals.wav",
        language="en",
        duration_sec=6.0,
        segments=[
            Segment(
                segment_id="seg_0001",
                start_sec=0.0,
                end_sec=3.0,
                text="Today we explore Large Language Model scaling.",
                speaker_id="SPEAKER_00",
            ),
            Segment(
                segment_id="seg_0002",
                start_sec=3.1,
                end_sec=6.0,
                text="Machine Learning changes everything.",
                speaker_id="SPEAKER_01",
            ),
        ],
        elapsed_sec=0.0,
    )

    prompts: list[str] = []

    def _fake_chat(system_prompt: str, user_content: str) -> tuple[str, int, int]:
        prompts.append(system_prompt)
        if len(prompts) == 1:
            assert "ZERO Chinese" not in system_prompt
            assert "NEVER leave any Chinese" not in system_prompt
            return (
                json.dumps(
                    {
                        "summary": "Explainer on LLM scaling and machine learning.",
                        "style_guide": "Natural spoken Mainland Mandarin.",
                        "speaker_profiles": {"SPEAKER_00": "Host", "SPEAKER_01": "Co-host"},
                        "glossary": {"Machine Learning": "机器学习"},
                    }
                ),
                120,
                60,
            )
        if len(prompts) == 2:
            assert "NEVER leave any Chinese" not in system_prompt
            payload = json.loads(user_content)
            # Case-insensitive boundary match for 'large language model'
            assert payload["items_to_translate"][0]["required_terms"] == {
                "large language model": "大语言模型"
            }
            return (
                json.dumps(
                    {
                        "translations": [
                            {
                                "segment_id": "seg_0001",
                                "text": "Today we explore Large Language Model scaling.",
                            },
                            {
                                "segment_id": "seg_0002",
                                "text": "机器学习改变了一切。",
                            },
                        ]
                    }
                ),
                180,
                80,
            )
        assert "Zero Chinese" not in system_prompt
        return (
            json.dumps(
                {
                    "translations": [
                        {
                            "segment_id": "seg_0001",
                            "text": "今天我们来看大语言模型扩展。",
                        }
                    ]
                }
            ),
            120,
            40,
        )

    tr = OpenAICompatTranslator(
        provider_name="openai_compat",
        model="fake-deepseek",
        max_cps_ratio=1.20,
        chat_fn=_fake_chat,
    )
    glossary = {"large language model": "大语言模型"}
    doc = translate(
        transcript,
        tmp_path / "04_translate",
        target_lang="zh",
        glossary=glossary,
        category="knowledge",
        translator_instance=tr,
    )

    assert len(prompts) == 3
    assert (tmp_path / "04_translate" / "translation_zh.json").exists()
    assert doc.source_lang == "en"
    assert doc.target_lang == "zh"
    # English multi-word auto-glossary key (> 12 chars) is preserved
    assert doc.glossary["Machine Learning"] == "机器学习"
    assert doc.segments[0].rewrite_rounds == 1
    assert doc.segments[0].translated_text == "今天我们来看大语言模型扩展。"

    ev = verify_translate(doc, glossary=glossary, max_cps_ratio=1.20, enable_llm_judge=False)
    assert ev.status == CheckStatus.PASS

    with pytest.raises(ValueError, match=r"Only Chinese \('zh'\) and English \('en'\)"):
        translate(transcript, target_lang="ja", translator_instance=tr)
