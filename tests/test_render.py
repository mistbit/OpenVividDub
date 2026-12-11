"""Unit tests for Atom 08 (`render`): adaptive ASS/SRT pagination, bilingual style & muxing."""

from __future__ import annotations

import platform
from pathlib import Path

import numpy as np

from open_vivid_dub.atoms.render import (
    build_subtitle_cues,
    render,
    verify_render,
    write_ass_file,
    write_srt_file,
)
from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.evals.render_eval import inspect_ass_file
from open_vivid_dub.providers.dubbers import write_pcm16_wav
from open_vivid_dub.schemas import (
    AlignedDoc,
    AlignedSegment,
    CheckStatus,
    SubtitleStyle,
)


def test_build_subtitle_cues_splits_long_lines_and_eliminates_overlaps() -> None:
    doc = AlignedDoc(
        source_lang="zh",
        target_lang="en",
        segments=[
            AlignedSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                start_sec=0.2,
                end_sec=7.5,
                source_text="这是一段非常非常长的中文旁白测试，用来验证英文超长字幕自动切分功能。",
                translated_text=(
                    "This is a deliberately very long English narration sentence designed to "
                    "verify that automatic punctuation and word pagination strictly respects "
                    "the two-line subtitle limit across both landscape and portrait screens."
                ),
            ),
            AlignedSegment(
                segment_id="seg_0002",
                speaker_id="SPEAKER_01",
                start_sec=7.45,  # Slight input overlap must be cleaned up
                end_sec=9.5,
                source_text="收到，立刻执行。",
                translated_text="Copy that, executing right now.",
            ),
        ],
    )

    # 16:9 landscape
    cues_16x9 = build_subtitle_cues(doc, width=1280, height=720)
    assert len(cues_16x9) >= 3
    for i in range(1, len(cues_16x9)):
        assert cues_16x9[i].start_sec >= cues_16x9[i - 1].end_sec
    assert all(len(c.lines) <= 2 for c in cues_16x9)

    # 9:16 portrait short drama
    cues_9x16 = build_subtitle_cues(doc, width=720, height=1280)
    assert len(cues_9x16) >= len(cues_16x9)
    assert all(len(c.lines) <= 2 for c in cues_9x16)


def test_adaptive_ass_playres_scaling_and_bilingual_mode(tmp_path: Path) -> None:
    doc = AlignedDoc(
        source_lang="zh",
        target_lang="en",
        segments=[
            AlignedSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                start_sec=0.5,
                end_sec=3.0,
                source_text="我们不就是豪门吗？",
                translated_text="Aren't we the elite?",
            )
        ],
    )

    # 4K landscape vs 720p portrait bilingual
    cues_4k = build_subtitle_cues(doc, width=3840, height=2160)
    ass_4k = write_ass_file(cues_4k, tmp_path / "sub_4k.ass", width=3840, height=2160)
    txt_4k = ass_4k.read_text(encoding="utf-8")
    assert "PlayResX: 3840" in txt_4k
    assert "PlayResY: 2160" in txt_4k
    assert ",108," in txt_4k  # 54 * (2160/1080) = 108px scaled cleanly for 4K

    style_bi = SubtitleStyle(bilingual=True, max_lines=2)
    cues_bi = build_subtitle_cues(doc, width=720, height=1280, style=style_bi)
    ass_bi = write_ass_file(
        cues_bi, tmp_path / "sub_bi.ass", width=720, height=1280, style=style_bi, box_backdrop=True
    )
    txt_bi = ass_bi.read_text(encoding="utf-8")
    assert "PlayResX: 720" in txt_bi and "PlayResY: 1280" in txt_bi
    assert "我们不就是豪门吗？" in txt_bi
    stats = inspect_ass_file(ass_bi, max_lines=2)
    assert stats["overlap_count"] == 0
    assert stats["over_line_limit_count"] == 0

    srt_p = write_srt_file(cues_bi, tmp_path / "sub_bi.srt")
    assert "00:00:00,500 --> 00:00:03,000" in srt_p.read_text(encoding="utf-8")


def test_render_burns_ass_and_muxes_dubbed_audio_with_av_sync(tmp_path: Path) -> None:
    vid = create_synthetic_video(tmp_path / "src.mp4", duration_sec=3.0, width=640, height=360)
    sr = 48000
    t = np.linspace(0.0, 2.8, int(sr * 2.8), endpoint=False, dtype=np.float32)
    dub_wav = tmp_path / "dubbed_audio_48k.wav"
    write_pcm16_wav(dub_wav, 0.25 * np.sin(2.0 * np.pi * 440.0 * t), sr)

    aligned = AlignedDoc(
        source_lang="zh",
        target_lang="en",
        segments=[
            AlignedSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                start_sec=0.3,
                end_sec=1.4,
                source_text="欢迎使用 OpenVividDub。",
                translated_text="Welcome to OpenVividDub.",
            ),
            AlignedSegment(
                segment_id="seg_0002",
                speaker_id="SPEAKER_00",
                start_sec=1.5,
                end_sec=2.7,
                source_text="全流程渲染测试完成。",
                translated_text="End-to-end rendering complete.",
            ),
        ],
    )

    out_dir = tmp_path / "08_render"
    res = render(
        vid,
        out_dir,
        audio_path=dub_wav,
        aligned_doc=aligned,
        burn_subtitles=True,
        prefer_hardware_encoder=False,
    )
    assert Path(res.output_video_path).exists()
    assert res.srt_path is not None and Path(res.srt_path).exists()
    assert res.ass_path is not None and Path(res.ass_path).exists()
    assert res.burned_subtitles is True
    assert res.width == 640 and res.height == 360

    ev = verify_render(res, expected_width=640, expected_height=360, max_av_drift_ms=60.0)
    assert ev.status == CheckStatus.PASS


def test_render_defaults_to_external_subtitles_without_burning(tmp_path: Path) -> None:
    vid = create_synthetic_video(tmp_path / "src.mp4", duration_sec=2.5, width=640, height=360)
    aligned = AlignedDoc(
        source_lang="zh",
        target_lang="en",
        segments=[
            AlignedSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                start_sec=0.2,
                end_sec=2.0,
                source_text="默认仅导出外挂字幕文件。",
                translated_text="Export external subtitle files by default.",
            )
        ],
    )

    res = render(
        vid,
        tmp_path / "08_render_ext",
        aligned_doc=aligned,
        prefer_hardware_encoder=False,
    )
    assert Path(res.output_video_path).exists()
    assert res.srt_path is not None and Path(res.srt_path).exists()
    assert res.ass_path is not None and Path(res.ass_path).exists()
    assert res.burned_subtitles is False

    ev = verify_render(res, expected_width=640, expected_height=360, max_av_drift_ms=60.0)
    assert ev.status == CheckStatus.PASS


def test_en_to_zh_cjk_subtitle_wrapping_and_font_selection(tmp_path: Path) -> None:
    doc = AlignedDoc(
        source_lang="en",
        target_lang="zh",
        segments=[
            AlignedSegment(
                segment_id="seg_0001",
                speaker_id="SPEAKER_00",
                start_sec=0.2,
                end_sec=4.5,
                source_text=(
                    "This is a moderately long English sentence for bilingual subtitle layout."
                ),
                translated_text="这是一段用来验证中文主字幕换行宽度与标点避头尾效果的测试台词。",
            )
        ],
    )

    # Landscape Chinese primary uses narrower CPL (<= 24) instead of English 42 CPL
    cues_16x9 = build_subtitle_cues(doc, width=1280, height=720)
    assert cues_16x9
    for cue in cues_16x9:
        assert all(len(ln) <= 24 for ln in cue.lines)
        for ln in cue.lines:
            assert ln[0] not in "，。！？；、："

    # Portrait Chinese primary uses <= 14 CPL
    cues_9x16 = build_subtitle_cues(doc, width=720, height=1280)
    assert cues_9x16
    assert all(len(ln) <= 14 for cue in cues_9x16 for ln in cue.lines)

    # Bilingual en -> zh: secondary English keeps wider Latin CPL (<= 50)
    style_bi = SubtitleStyle(bilingual=True, max_lines=2)
    cues_bi = build_subtitle_cues(doc, width=1280, height=720, style=style_bi)
    assert cues_bi
    assert any(cue.secondary_lines for cue in cues_bi)
    for cue in cues_bi:
        if cue.secondary_lines:
            assert all(len(ln) <= 50 for ln in cue.secondary_lines)

    # Default Arial upgrades to CJK-capable font when CJK cues are present
    ass_default = write_ass_file(cues_bi, tmp_path / "zh_default.ass", width=1280, height=720)
    txt_default = ass_default.read_text(encoding="utf-8")
    expected_font = "Hiragino Sans GB" if platform.system() == "Darwin" else (
        "Microsoft YaHei" if platform.system() == "Windows" else "Noto Sans CJK SC"
    )
    assert f"Style: Default,{expected_font}," in txt_default

    # Explicit non-Arial custom font is preserved verbatim
    custom_style = SubtitleStyle(font_name="PingFang SC")
    ass_custom = write_ass_file(
        cues_bi, tmp_path / "zh_custom.ass", width=1280, height=720, style=custom_style
    )
    assert "Style: Default,PingFang SC," in ass_custom.read_text(encoding="utf-8")
