"""Unit tests for Atom 03 (`transcribe`) alignment, diarization smoothing, refs, and registry."""

from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from open_vivid_dub.atoms.transcribe import transcribe, verify_transcribe
from open_vivid_dub.evals.transcribe_eval import parse_rttm
from open_vivid_dub.lang import normalize_lang_code, validate_supported_lang
from open_vivid_dub.providers.base import BaseTranscriber
from open_vivid_dub.providers.transcribers import (
    TRANSCRIBER_REGISTRY,
    SpeakerTurn,
    _reattach_punctuation_to_aligned,
    _to_simplified_zh,
    align_segments_with_diarization,
    build_vad_chunks,
    extract_speaker_refs,
    write_rttm,
)
from open_vivid_dub.schemas import CheckStatus, Segment, TranscriptDoc


def _write_mono_wav(path: Path, samples: np.ndarray, *, sr: int = 48000) -> Path:
    pcm = (np.clip(samples, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_transcriber_registry_and_no_circular_import() -> None:
    names = TRANSCRIBER_REGISTRY.list_names()
    assert "mlx_whisper" in names
    assert "mlx_whisper_v3" in names
    assert "mlx_whisper_turbo_q4" in names
    assert "qwen3_asr" in names
    assert "qwen3_asr" in names

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from open_vivid_dub.providers.transcribers import TRANSCRIBER_REGISTRY",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_align_segments_splits_speakers_smooths_flicker_and_pauses() -> None:
    diar_turns = [
        SpeakerTurn(start_sec=0.0, end_sec=2.1, speaker_id="RAW_A"),
        # Tiny 0.12s bleed inside RAW_A that should be smoothed away
        SpeakerTurn(start_sec=0.95, end_sec=1.07, speaker_id="RAW_B"),
        SpeakerTurn(start_sec=2.15, end_sec=4.2, speaker_id="RAW_B"),
        SpeakerTurn(start_sec=5.5, end_sec=7.0, speaker_id="RAW_B"),
    ]
    raw_segments = [
        {
            "start": 0.0,
            "end": 4.2,
            "text": "你好世界，欢迎来到测试。",
            "words": [
                {"word": "你好", "start": 0.1, "end": 0.9, "probability": 0.96},
                # Short 0.15s word overlapping tiny RAW_B bleed -> smoothed to SPEAKER_00
                {"word": "世", "start": 0.95, "end": 1.1, "probability": 0.90},
                {"word": "界，", "start": 1.15, "end": 2.0, "probability": 0.95},
                # Real speaker switch to SPEAKER_01
                {"word": "欢迎", "start": 2.2, "end": 3.0, "probability": 0.94},
                {"word": "来到测试。", "start": 3.05, "end": 4.1, "probability": 0.92},
            ],
        },
        # Single Whisper segment with a 1.4s internal silence pause -> should split into 2
        {
            "start": 4.2,
            "end": 7.0,
            "text": "是的。没问题。",
            "words": [
                {"word": "是的。", "start": 4.2, "end": 4.5, "probability": 0.91},
                {"word": "没问题。", "start": 5.9, "end": 6.8, "probability": 0.93},
            ],
        },
        # Hallucinated silent repetition -> should be dropped
        {
            "start": 8.0,
            "end": 9.0,
            "text": "谢谢观看谢谢观看谢谢观看",
            "no_speech_prob": 0.95,
            "compression_ratio": 3.2,
        },
    ]

    segs = align_segments_with_diarization(raw_segments, diar_turns, language="zh")
    assert len(segs) == 4
    assert [s.segment_id for s in segs] == ["seg_0001", "seg_0002", "seg_0003", "seg_0004"]
    assert segs[0].speaker_id == "SPEAKER_00"
    assert segs[0].text == "你好世界，"
    assert segs[1].speaker_id == "SPEAKER_01"
    assert segs[1].text == "欢迎来到测试。"
    assert segs[2].speaker_id == "SPEAKER_01"
    assert segs[2].text == "是的。"
    assert segs[3].speaker_id == "SPEAKER_01"
    assert segs[3].text == "没问题。"


def test_rttm_roundtrip_and_extract_clean_speaker_refs(tmp_path: Path) -> None:
    sr = 48000
    t = np.linspace(0.0, 10.0, sr * 10, endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2 * np.pi * 220 * t)
    wav_path = _write_mono_wav(tmp_path / "vocals.wav", audio, sr=sr)

    segments = [
        # Clean SPEAKER_00 clip
        Segment(
            segment_id="seg_0001",
            start_sec=0.2,
            end_sec=3.0,
            text="第一句",
            speaker_id="SPEAKER_00",
        ),
        # Overlapping region between SPEAKER_00 and SPEAKER_01 -> should be avoided!
        Segment(
            segment_id="seg_0002",
            start_sec=3.5,
            end_sec=5.5,
            text="重叠甲",
            speaker_id="SPEAKER_00",
        ),
        Segment(
            segment_id="seg_0003",
            start_sec=4.0,
            end_sec=6.0,
            text="重叠乙",
            speaker_id="SPEAKER_01",
        ),
        # Clean SPEAKER_01 clip
        Segment(
            segment_id="seg_0004",
            start_sec=6.5,
            end_sec=9.5,
            text="干净乙",
            speaker_id="SPEAKER_01",
        ),
    ]

    refs = extract_speaker_refs(wav_path, segments, tmp_path / "out")
    assert len(refs) == 2
    by_spk = {r.speaker_id: r for r in refs}
    assert by_spk["SPEAKER_00"].source_segment_ids == ["seg_0001"]
    assert by_spk["SPEAKER_01"].source_segment_ids == ["seg_0004"]
    assert by_spk["SPEAKER_00"].reference_text == "第一句"
    assert Path(by_spk["SPEAKER_01"].audio_path).exists()

    rttm_p = write_rttm(
        [
            SpeakerTurn(start_sec=0.2, end_sec=3.0, speaker_id="SPEAKER_00"),
            SpeakerTurn(start_sec=6.5, end_sec=9.5, speaker_id="SPEAKER_01"),
        ],
        tmp_path / "out" / "diarization.rttm",
    )
    parsed = parse_rttm(rttm_p)
    assert len(parsed) == 2
    assert parsed[0].speaker == "SPEAKER_00"
    assert abs(parsed[1].end - 9.5) < 1e-2


def test_transcribe_atom_wrapper_and_verify(tmp_path: Path) -> None:
    gt_doc = TranscriptDoc(
        provider="gt",
        source_audio_path="gt.wav",
        language="zh",
        duration_sec=4.0,
        segments=[
            Segment(
                segment_id="seg_0001",
                start_sec=0.1,
                end_sec=2.0,
                text="你好世界",
                speaker_id="SPEAKER_00",
            ),
            Segment(
                segment_id="seg_0002",
                start_sec=2.1,
                end_sec=3.9,
                text="测试完成",
                speaker_id="SPEAKER_01",
            ),
        ],
        elapsed_sec=0.0,
    )
    gt_json = tmp_path / "gt_transcript.json"
    gt_json.write_text(gt_doc.model_dump_json(indent=2), encoding="utf-8")
    gt_rttm = write_rttm(
        [
            SpeakerTurn(start_sec=0.1, end_sec=2.0, speaker_id="SPEAKER_00"),
            SpeakerTurn(start_sec=2.1, end_sec=3.9, speaker_id="SPEAKER_01"),
        ],
        tmp_path / "gt.rttm",
    )

    class _FakeTranscriber(BaseTranscriber):
        name = "fake_asr"
        unloaded = False

        def transcribe(
            self,
            vocals_audio: Path,
            output_dir: Path,
            *,
            language: str | None = "zh",
            diarize: bool = True,
        ) -> TranscriptDoc:
            output_dir.mkdir(parents=True, exist_ok=True)
            return gt_doc.model_copy(update={"provider": "fake_asr"})

        def unload(self) -> None:
            self.unloaded = True

    fake = _FakeTranscriber()
    doc = transcribe(tmp_path / "in.wav", tmp_path / "out", transcriber_instance=fake)
    assert fake.unloaded is False  # caller owns passed instance
    ev = verify_transcribe(doc, gt_transcript_path=gt_json, gt_rttm_path=gt_rttm)
    assert ev.status == CheckStatus.PASS
    assert ev.used_ground_truth is True


def test_build_vad_chunks_and_punctuation_reattachment() -> None:
    turns = [
        SpeakerTurn(start_sec=0.5, end_sec=8.0, speaker_id="SPEAKER_00"),
        SpeakerTurn(start_sec=8.4, end_sec=16.0, speaker_id="SPEAKER_01"),
        SpeakerTurn(start_sec=20.0, end_sec=32.0, speaker_id="SPEAKER_00"),
    ]
    chunks = build_vad_chunks(turns, total_duration_sec=35.0, max_chunk_sec=24.0)
    assert len(chunks) == 2
    assert chunks[0][1] <= chunks[1][0]  # strictly disjoint

    class _Item:
        def __init__(self, text: str, start_time: float, end_time: float) -> None:
            self.text = text
            self.start_time = start_time
            self.end_time = end_time

    items = [
        _Item("你", 0.1, 0.2),
        _Item("好", 0.2, 0.35),
        _Item("世", 0.4, 0.5),
        _Item("界", 0.5, 0.65),
        _Item("AI", 0.9, 1.15),
        _Item("真", 1.2, 1.35),
        _Item("棒", 1.35, 1.55),
    ]
    segs = _reattach_punctuation_to_aligned("你好世界。AI真棒！", items, time_offset_sec=10.0)
    assert len(segs) == 2
    assert segs[0]["text"] == "你好世界。"
    assert segs[0]["start"] == 10.1
    assert segs[1]["text"] == "AI真棒！"
    assert segs[1]["end"] == 11.55


def test_vad_chunks_punctuation_reattach_and_simplified_norm() -> None:
    turns = [
        SpeakerTurn(0.5, 8.0, "SPEAKER_00"),
        SpeakerTurn(8.8, 18.0, "SPEAKER_01"),
        SpeakerTurn(21.0, 29.0, "SPEAKER_00"),
    ]
    chunks = build_vad_chunks(turns, total_duration_sec=30.0, max_chunk_sec=24.0)
    assert len(chunks) == 2
    assert chunks[0][0] < 0.5 and chunks[0][1] > 18.0
    assert chunks[1][0] > chunks[0][1]

    class _Item:
        def __init__(self, text: str, s: float, e: float) -> None:
            self.text = text
            self.start_time = s
            self.end_time = e

    reattached = _reattach_punctuation_to_aligned(
        "你好，Hello world！",
        [
            _Item("你", 0.0, 0.2),
            _Item("好", 0.2, 0.4),
            _Item("Hello", 0.5, 0.8),
            _Item("world", 0.8, 1.1),
        ],
    )
    assert "".join(s["text"] for s in reattached) == "你好，Hello world！"
    assert _to_simplified_zh("還是適合年輕的人群", "zh") == "还是适合年轻的人群"
    assert _to_simplified_zh("還是適合年輕的人群", "zh-CN") == "还是适合年轻的人群"
    assert normalize_lang_code("en-US") == "en"
    assert normalize_lang_code("zh-Hans") == "zh"
    assert validate_supported_lang("zh") == "zh"
    assert validate_supported_lang("zh-Hans") == "zh"
    assert validate_supported_lang("en-US") == "en"
    for bad_lang in ("ja", "ko", "es", "fr", "de"):
        with pytest.raises(ValueError, match=r"Only Chinese \('zh'\) and English \('en'\)"):
            validate_supported_lang(bad_lang)


def test_reattach_punctuation_english_contractions_abbrev_and_unmatched_tail() -> None:
    class _Item:
        def __init__(self, text: str, s: float, e: float) -> None:
            self.text = text
            self.start_time = s
            self.end_time = e

    # Case mismatch ("Wait" vs "wait"), contraction ("It's" vs "its"),
    # abbreviation ("Dr. Smith"), and decimal ("3.5") must NOT spuriously split!
    items = [
        _Item("wait", 0.0, 0.3),
        _Item("its", 0.4, 0.6),
        _Item("dr", 0.7, 0.9),
        _Item("smith", 0.9, 1.2),
        _Item("with", 1.3, 1.5),
        _Item("3.5", 1.5, 1.9),
        _Item("percent", 1.9, 2.3),
        _Item("next", 2.4, 2.7),
        _Item("topic", 2.7, 3.0),
    ]
    segs = _reattach_punctuation_to_aligned(
        "Wait! It's Dr. Smith with 3.5 percent. Next topic!",
        items,
    )
    assert len(segs) == 3
    assert segs[0]["text"] == "Wait!"
    assert segs[1]["text"] == "It's Dr. Smith with 3.5 percent."
    assert segs[2]["text"] == "Next topic!"

    # Long unmatched trailing words must NOT be duplicated onto last matched word
    partial_items = [
        _Item("hello", 0.0, 0.4),
        _Item("world", 0.4, 0.8),
    ]
    segs_partial = _reattach_punctuation_to_aligned(
        "Hello world and many omitted trailing tokens here.",
        partial_items,
    )
    assert len(segs_partial) == 1
    assert segs_partial[0]["text"] == "Hello world"
