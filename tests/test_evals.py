"""Mathematical & end-to-end verification tests for all 8 atomic evaluators."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from open_vivid_dub.bench.synthesizer import create_synthetic_video
from open_vivid_dub.evals import (
    compute_cer_mixed,
    compute_chrf,
    compute_der,
    compute_si_sdr_db,
    evaluate_detect_subs,
    evaluate_dub,
    evaluate_erase,
    evaluate_mix,
    evaluate_render,
    evaluate_separate,
    evaluate_transcribe,
    evaluate_translate,
)
from open_vivid_dub.evals.transcribe_eval import DiarTurn
from open_vivid_dub.schemas import (
    AlignedDoc,
    AlignedSegment,
    BBox,
    CheckStatus,
    DubManifest,
    DubSegment,
    EraseResult,
    MixResult,
    RenderResult,
    Segment,
    SeparateResult,
    SubtitleMaskDoc,
    SubtitleMaskEvent,
    TranscriptDoc,
    TranslatedDoc,
    TranslatedSegment,
)


def _write_mono_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = (np.clip(samples, -0.99, 0.99) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_separate_si_sdr_math_and_eval(tmp_path: Path) -> None:
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    ref = 0.4 * np.sin(2 * np.pi * 440 * t)
    rng = np.random.default_rng(42)
    # 10% amplitude noise -> theoretical SNR ~ 20 dB
    noise = 0.04 * rng.standard_normal(len(t))
    est_clean = 1.5 * ref  # Scale-invariant: scaling by 1.5x should still yield very high SI-SDR
    est_noisy = ref + noise

    assert compute_si_sdr_db(est_clean, ref, align_lag=False) > 60.0
    snr_val = compute_si_sdr_db(est_noisy, ref, align_lag=False)
    assert 16.0 <= snr_val <= 20.0

    gt_v = _write_mono_wav(tmp_path / "gt_v.wav", ref)
    gt_b = _write_mono_wav(tmp_path / "gt_b.wav", 0.2 * np.sin(2 * np.pi * 220 * t))
    est_v = _write_mono_wav(tmp_path / "est_v.wav", est_noisy)
    est_b = _write_mono_wav(tmp_path / "est_b.wav", 0.2 * np.sin(2 * np.pi * 220 * t))

    res = SeparateResult(
        provider="dummy_sep",
        input_audio_path=str(gt_v),
        vocals_path=str(est_v),
        bgm_path=str(est_b),
        sample_rate=16000,
        duration_sec=2.0,
        elapsed_sec=0.1,
    )
    ev = evaluate_separate(res, gt_vocals_path=gt_v, gt_bgm_path=gt_b, min_sisdr_db=14.0)
    assert ev.status == CheckStatus.PASS
    assert ev.used_ground_truth is True


def test_transcribe_mixed_cer_and_hungarian_der(tmp_path: Path) -> None:
    # Exact match ignoring Chinese/English punctuation
    assert compute_cer_mixed("这个 ROI 很高，AI 模型很强！", "这个ROI很高 AI模型很强") == 0.0
    # 1 wrong char out of 5 tokens -> 0.20
    assert compute_cer_mixed("今天天气很好", "今天天气不错") == pytest.approx(2 / 6, rel=0.05)

    # Permuted speaker IDs (A<->S1, B<->S0) must yield DER == 0.0 via Hungarian assignment
    ref = [
        DiarTurn(0.0, 3.0, "SPEAKER_00"),
        DiarTurn(3.0, 6.0, "SPEAKER_01"),
    ]
    hyp_perfect = [
        DiarTurn(0.0, 3.0, "SPK_B"),
        DiarTurn(3.0, 6.0, "SPK_A"),
    ]
    stats_ok = compute_der(hyp_perfect, ref)
    assert stats_ok["der"] == pytest.approx(0.0, abs=1e-4)

    # Swapping half of SPEAKER_01 onto SPEAKER_00 -> high speaker confusion
    hyp_confused = [
        DiarTurn(0.0, 4.5, "SPK_B"),
        DiarTurn(4.5, 6.0, "SPK_A"),
    ]
    stats_bad = compute_der(hyp_confused, ref, collar_sec=0.0)
    assert stats_bad["confusion_rate"] == pytest.approx(0.25, abs=0.02)

    gt_doc = TranscriptDoc(
        provider="gt",
        source_audio_path="/tmp/v.wav",
        duration_sec=6.0,
        segments=[
            Segment(segment_id="s1", start_sec=0.0, end_sec=3.0, text="你好世界", speaker_id="A"),
            Segment(segment_id="s2", start_sec=3.0, end_sec=6.0, text="再见朋友", speaker_id="B"),
        ],
        elapsed_sec=0.0,
    )
    gt_p = tmp_path / "transcript.json"
    gt_p.write_text(gt_doc.model_dump_json(), encoding="utf-8")
    ev = evaluate_transcribe(gt_doc, gt_transcript_path=gt_p)
    assert ev.status == CheckStatus.PASS


def test_translate_cps_glossary_and_chrf(tmp_path: Path) -> None:
    assert compute_chrf(
        "Cut the act, I saw through your tricks.", "Cut the act, I saw through your tricks."
    ) == pytest.approx(100.0)

    doc = TranslatedDoc(
        provider="deepseek",
        model="v4.1-flash",
        glossary={"大模型": "LLM"},
        segments=[
            TranslatedSegment(
                segment_id="s1",
                start_sec=0.0,
                end_sec=3.0,
                source_text="这个大模型太强了。",
                translated_text="This LLM is insanely strong.",
                target_duration_sec=3.0,
            )
        ],
        elapsed_sec=0.2,
    )
    gt_p = tmp_path / "translation_en.json"
    gt_p.write_text(doc.model_dump_json(), encoding="utf-8")
    ev = evaluate_translate(doc, gt_translation_path=gt_p)
    assert ev.status == CheckStatus.PASS
    metrics = {m.name: m.value for m in ev.metrics}
    assert metrics["glossary_hit_rate"] == 1.0
    assert metrics["chrf_vs_human_ref"] == 100.0


def test_dub_and_mix_evaluators(tmp_path: Path) -> None:
    t = np.linspace(0, 2.0, 48000 * 2, endpoint=False)
    # 0.25 amplitude sine (~ -15 dBFS, well below -1 dBFS peak)
    sig = 0.22 * np.sin(2 * np.pi * 300 * t)
    wav_p = _write_mono_wav(tmp_path / "seg1.wav", sig, sr=48000)

    dub_manifest = DubManifest(
        provider="qwen3_mlx",
        target_lang="en",
        segments=[
            DubSegment(
                segment_id="s1",
                speaker_id="SPEAKER_00",
                text="Hello world.",
                target_start_sec=0.0,
                target_end_sec=2.0,
                audio_path=str(wav_p),
                actual_duration_sec=2.0,
                sample_rate=48000,
                provider="qwen3_mlx",
                roundtrip_wer=0.02,
                speaker_sim=0.81,
            )
        ],
        elapsed_sec=0.4,
    )
    dub_ev = evaluate_dub(dub_manifest)
    assert dub_ev.status == CheckStatus.PASS

    aligned = AlignedDoc(
        segments=[
            AlignedSegment(
                segment_id="s1",
                speaker_id="SPEAKER_00",
                start_sec=0.0,
                end_sec=2.0,
                source_text="你好",
                translated_text="Hello",
                applied_speed_ratio=1.05,
            )
        ]
    )
    aligned_p = tmp_path / "aligned.json"
    aligned_p.write_text(aligned.model_dump_json(), encoding="utf-8")
    mix_res = MixResult(
        dubbed_audio_path=str(wav_p),
        aligned_doc_path=str(aligned_p),
        duration_sec=2.0,
        elapsed_sec=0.1,
    )
    mix_ev = evaluate_mix(mix_res, target_lufs=-14.0, lufs_tolerance=3.5)
    assert mix_ev.status == CheckStatus.PASS


def test_detect_subs_erase_vmaf_and_render_evals(tmp_path: Path) -> None:
    clean = create_synthetic_video(tmp_path / "clean.mp4", width=640, height=360, duration_sec=2.0)

    gt_masks = SubtitleMaskDoc(
        provider="gt",
        video_path=str(clean),
        width=640,
        height=360,
        fps=30.0,
        events=[
            SubtitleMaskEvent(
                event_id="sub_1",
                start_sec=0.2,
                end_sec=1.8,
                start_frame=6,
                end_frame=54,
                bbox=BBox(x1=120, y1=300, x2=520, y2=345),
                text="你好世界",
                category="subtitle",
            ),
            SubtitleMaskEvent(
                event_id="logo_1",
                start_sec=0.0,
                end_sec=2.0,
                start_frame=0,
                end_frame=60,
                bbox=BBox(x1=500, y1=10, x2=630, y2=45),
                text="Logo",
                category="logo",
            ),
        ],
        elapsed_sec=0.0,
    )
    gt_mask_p = tmp_path / "subtitle_masks.json"
    gt_mask_p.write_text(gt_masks.model_dump_json(), encoding="utf-8")

    # Good detector: detects only the subtitle, ignores the corner logo
    pred_good = gt_masks.model_copy(update={"provider": "rapidocr", "events": [gt_masks.events[0]]})
    det_ev = evaluate_detect_subs(pred_good, gt_mask_path=gt_mask_p)
    assert det_ev.status == CheckStatus.PASS
    assert {m.name: m.value for m in det_ev.metrics}["non_subtitle_fp_rate"] == 0.0

    # Bad detector: also misclassifies the logo as a subtitle -> FAIL on non_subtitle_fp_rate
    bad_logo_ev = gt_masks.events[1].model_copy(update={"category": "subtitle"})
    pred_bad = gt_masks.model_copy(
        update={"provider": "naive", "events": [gt_masks.events[0], bad_logo_ev]}
    )
    det_bad_ev = evaluate_detect_subs(pred_bad, gt_mask_path=gt_mask_p)
    assert det_bad_ev.status == CheckStatus.FAIL

    # Identical clean video -> lossless PSNR (100 dB), VMAF ~ 100, flicker == 1.0
    erase_res = EraseResult(
        provider="oracle",
        mode="clean",
        input_video_path=str(clean),
        mask_doc_path=str(gt_mask_p),
        clean_video_path=str(clean),
        elapsed_sec=0.1,
    )
    er_ev = evaluate_erase(erase_res, gt_clean_video_path=clean, gt_mask_path=gt_mask_p)
    assert er_ev.status == CheckStatus.PASS
    er_metrics = {m.name: m.value for m in er_ev.metrics}
    assert er_metrics["non_mask_psnr_db"] == 100.0
    assert er_metrics["mask_temporal_flicker_ratio"] == 1.0
    assert er_metrics["vmaf_score"] >= 97.0

    # Render eval with clean ASS file
    ass_p = tmp_path / "out.ass"
    ass_p.write_text(
        "[Events]\n"
        "Dialogue: 0,0:00:00.20,0:00:01.00,Sub,,0,0,0,,Hello world\n"
        "Dialogue: 0,0:00:01.10,0:00:01.90,Sub,,0,0,0,,Line 1\\NLine 2\n",
        encoding="utf-8",
    )
    ren_ev = evaluate_render(
        RenderResult(
            output_video_path=str(clean),
            ass_path=str(ass_p),
            width=640,
            height=360,
            duration_sec=2.0,
            elapsed_sec=0.1,
        ),
        expected_width=640,
        expected_height=360,
        max_av_drift_ms=80.0,
    )
    assert ren_ev.status == CheckStatus.PASS
