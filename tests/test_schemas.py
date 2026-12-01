"""Unit tests for core Pydantic data contracts and provider registry."""

from __future__ import annotations

import pytest

from open_vivid_dub.providers import ProviderRegistry
from open_vivid_dub.schemas import (
    BBox,
    Segment,
    SubtitleMaskDoc,
    SubtitleMaskEvent,
    TranscriptDoc,
    WordTimestamp,
)


def test_segment_validation_rejects_inverted_timestamps() -> None:
    with pytest.raises(ValueError, match="end_sec must be > start_sec"):
        Segment(segment_id="s1", start_sec=2.0, end_sec=1.5, text="测试")


def test_transcript_doc_json_roundtrip() -> None:
    doc = TranscriptDoc(
        provider="mlx_whisper",
        source_audio_path="/tmp/vocals.wav",
        language="zh",
        duration_sec=12.5,
        segments=[
            Segment(
                segment_id="seg_0001",
                start_sec=0.5,
                end_sec=3.2,
                text="大家好，欢迎收看本期节目",
                speaker_id="SPEAKER_00",
                words=[WordTimestamp(word="大家", start_sec=0.5, end_sec=0.9, confidence=0.98)],
            )
        ],
        elapsed_sec=1.2,
    )
    loaded = TranscriptDoc.model_validate_json(doc.model_dump_json())
    assert loaded.segments[0].duration_sec == pytest.approx(2.7)
    assert loaded.segments[0].words[0].word == "大家"


def test_subtitle_mask_doc_bbox_dimensions() -> None:
    event = SubtitleMaskEvent(
        event_id="e1",
        start_sec=0.0,
        end_sec=2.0,
        start_frame=0,
        end_frame=60,
        bbox=BBox(x1=100, y1=900, x2=1820, y2=1020),
        text="测试硬字幕",
        category="subtitle",
    )
    doc = SubtitleMaskDoc(
        provider="rapidocr",
        video_path="/tmp/in.mp4",
        width=1920,
        height=1080,
        fps=30.0,
        events=[event],
        elapsed_sec=0.5,
    )
    assert doc.events[0].bbox.width == 1720
    assert doc.events[0].bbox.height == 120


def test_provider_registry_create_and_unknown_error() -> None:
    reg: ProviderRegistry[dict[str, str]] = ProviderRegistry("tts")
    reg.register("dummy", lambda model="v1": {"model": model})
    assert reg.list_names() == ["dummy"]
    assert reg.create("dummy", model="v2") == {"model": "v2"}
    with pytest.raises(KeyError, match="Unknown tts provider 'missing'"):
        reg.create("missing")
