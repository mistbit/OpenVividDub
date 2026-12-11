"""Pluggable ASR + Speaker Diarization + Reference Extractor providers (Apple Silicon MLX)."""

from __future__ import annotations

import gc
import inspect
import os
import re
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from open_vivid_dub.config import get_settings
from open_vivid_dub.lang import normalize_lang_code, validate_supported_lang
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.providers.base import BaseTranscriber, ProviderRegistry
from open_vivid_dub.schemas import Segment, SpeakerRef, TranscriptDoc, WordTimestamp

ASR_SAMPLE_RATE = 16000
REF_SAMPLE_RATE = 48000

DEFAULT_WHISPER_REPOS: dict[str, str] = {
    # Fast high-accuracy Whisper Large V3 Turbo on Apple Silicon MLX
    "mlx_whisper": "mlx-community/whisper-large-v3-turbo",
    # Full Whisper Large V3 (1.55B) on Apple Silicon MLX
    "mlx_whisper_v3": "mlx-community/whisper-large-v3-mlx",
    # Compact 4-bit Turbo for ultra-low memory usage
    "mlx_whisper_turbo_q4": "mlx-community/whisper-large-v3-turbo-q4",
}

DEFAULT_QWEN3_ASR_REPO = "mlx-community/Qwen3-ASR-1.7B-8bit"
DEFAULT_QWEN3_ALIGNER_REPO = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"

DEFAULT_ZH_INITIAL_PROMPT = "以下是普通话的句子，使用简体中文和标点符号。"

_QWEN_LANG_MAP: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
}

_ABBREV_STEMS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "fig",
        "no",
        "inc",
        "ltd",
        "corp",
        "vol",
        "approx",
        "est",
        "dept",
        "gov",
        "gen",
        "sen",
        "rep",
        "jan",
        "feb",
        "mar",
        "apr",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)
_DOTTED_INITIALISM_RE = re.compile(r"(?:[a-z]\.){2,}$")
_OPENCC_T2S: Any | None = None


@dataclass(slots=True)
class SpeakerTurn:
    """Single speaker activity interval emitted by diarization."""

    start_sec: float
    end_sec: float
    speaker_id: str


def _to_simplified_zh(text: str, language: str | None) -> str:
    """Normalize accidental Traditional Chinese drift into Simplified Chinese for `zh` ASR."""
    if not text or normalize_lang_code(language, default="") != "zh":
        return text
    global _OPENCC_T2S
    if _OPENCC_T2S is None:
        try:
            import opencc  # type: ignore[import-untyped]

            _OPENCC_T2S = opencc.OpenCC("t2s")
        except ImportError:
            return text
    return str(_OPENCC_T2S.convert(text))


def decode_mono_f32(audio_path: Path, *, sample_rate: int = ASR_SAMPLE_RATE) -> np.ndarray:
    """Decode any audio/video file to 1D float32 mono PCM using resolved `ffmpeg`."""
    proc = subprocess.run(
        [
            resolve_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise RuntimeError(f"FFmpeg audio decode failed for {audio_path}: {err}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _write_mono_wav(path: Path, samples: np.ndarray, *, sample_rate: int = REF_SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -0.999, 0.999) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def write_rttm(turns: list[SpeakerTurn], output_path: Path, *, file_id: str = "audio") -> Path:
    """Write standard NIST RTTM file for speaker diarization turns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for t in sorted(turns, key=lambda item: (item.start_sec, item.end_sec)):
        dur = max(0.0, t.end_sec - t.start_sec)
        if dur <= 0.0:
            continue
        lines.append(
            f"SPEAKER {file_id} 1 {t.start_sec:.3f} {dur:.3f} <NA> <NA> {t.speaker_id} <NA> <NA>"
        )
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output_path


def _normalize_speaker_turns(turns: list[SpeakerTurn]) -> list[SpeakerTurn]:
    """Renumber speakers chronologically as `SPEAKER_00`, `SPEAKER_01`, ..."""
    ordered = sorted(
        (t for t in turns if t.end_sec > t.start_sec),
        key=lambda item: (item.start_sec, item.end_sec),
    )
    mapping: dict[str, str] = {}
    out: list[SpeakerTurn] = []
    for t in ordered:
        if t.speaker_id not in mapping:
            mapping[t.speaker_id] = f"SPEAKER_{len(mapping):02d}"
        out.append(
            SpeakerTurn(
                start_sec=round(max(0.0, t.start_sec), 3),
                end_sec=round(t.end_sec, 3),
                speaker_id=mapping[t.speaker_id],
            )
        )
    return out


def build_vad_chunks(
    diar_turns: list[SpeakerTurn],
    total_duration_sec: float,
    *,
    max_chunk_sec: float = 24.0,
    merge_gap_sec: float = 1.2,
    pad_sec: float = 0.15,
) -> list[tuple[float, float]]:
    """Group neural VAD turns into disjoint speech chunks (`<= max_chunk_sec`) at real pauses.

    Prevents blind 30s sliding-window sentence drops in Whisper and long-context drift in ASR.
    """
    if not diar_turns or total_duration_sec <= 0:
        return [(0.0, total_duration_sec)] if total_duration_sec > 0 else []

    # Step 1: Merge overlapping / near-touching turns into clean speech islands
    sorted_turns = sorted(
        (t for t in diar_turns if t.end_sec > t.start_sec),
        key=lambda item: (item.start_sec, item.end_sec),
    )
    islands: list[list[float]] = []
    for t in sorted_turns:
        if not islands or t.start_sec > islands[-1][1] + 0.05:
            islands.append([max(0.0, t.start_sec), min(total_duration_sec, t.end_sec)])
        else:
            islands[-1][1] = max(islands[-1][1], min(total_duration_sec, t.end_sec))

    # Step 2: Greedily group consecutive islands within `max_chunk_sec` & `merge_gap_sec`
    grouped: list[list[float]] = []
    for s, e in islands:
        if not grouped:
            grouped.append([s, e])
        elif (e - grouped[-1][0]) <= max_chunk_sec and (s - grouped[-1][1]) <= merge_gap_sec:
            grouped[-1][1] = max(grouped[-1][1], e)
        else:
            grouped.append([s, e])

    # Step 3: Pad slightly into silence without overlapping neighboring chunks
    padded: list[tuple[float, float]] = []
    for idx, (s, e) in enumerate(grouped):
        left_bound = 0.0 if idx == 0 else 0.5 * (grouped[idx - 1][1] + s)
        right_bound = (
            total_duration_sec if idx + 1 == len(grouped) else 0.5 * (e + grouped[idx + 1][0])
        )
        cs = round(max(left_bound, s - pad_sec), 3)
        ce = round(min(right_bound, e + pad_sec), 3)
        if ce - cs >= 0.1:
            padded.append((cs, ce))
    return padded or [(0.0, total_duration_sec)]


class PyannoteDiarizer:
    """Local `pyannote/speaker-diarization-3.1` diarizer with Apple MPS support & WeSpeaker."""

    def __init__(
        self,
        *,
        model_id: str = "pyannote/speaker-diarization-3.1",
        hf_token: str | None = None,
        prefer_mps: bool = True,
    ) -> None:
        self.model_id = model_id
        self.hf_token = hf_token
        self.prefer_mps = prefer_mps
        self._pipeline: Any | None = None
        self._device: str = "cpu"

    def _resolve_token(self) -> str:
        tok = self.hf_token or os.environ.get("HF_TOKEN") or get_settings().hf_token
        if not tok:
            raise RuntimeError(
                "HF_TOKEN is required for local pyannote diarization. "
                "Set HF_TOKEN in `.env` after accepting pyannote/speaker-diarization-3.1."
            )
        return tok

    def _ensure_loaded(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from pyannote.audio import Pipeline  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "pyannote.audio is not installed. Run `uv sync --extra transcribe`."
            ) from exc

        token = self._resolve_token()
        sig = inspect.signature(Pipeline.from_pretrained)
        try:
            if "token" in sig.parameters:
                pipeline = Pipeline.from_pretrained(self.model_id, token=token)
            else:
                pipeline = Pipeline.from_pretrained(self.model_id, use_auth_token=token)
        except Exception as exc:
            # pyannote.audio 4.x eagerly fetches `speaker-diarization-community-1/plda`
            # even when loading `speaker-diarization-3.1` (`AgglomerativeClustering`,
            # which does not use PLDA). Fall back to instantiating 3.1 directly from its
            # authorized config.yaml when clustering does not require PLDA.
            if "speaker-diarization-community-1" not in str(exc):
                raise
            pipeline = self._load_non_vbx_pipeline_from_config(token)
        if pipeline is None:
            raise RuntimeError(
                f"Failed to load pyannote pipeline '{self.model_id}'. Verify HF_TOKEN access."
            )

        if self.prefer_mps and torch.backends.mps.is_available():
            try:
                pipeline.to(torch.device("mps"))
                self._device = "mps"
            except Exception:
                pipeline.to(torch.device("cpu"))
                self._device = "cpu"
        else:
            self._device = "cpu"

        self._pipeline = pipeline
        return self._pipeline

    def _load_non_vbx_pipeline_from_config(self, token: str) -> Any:
        """Instantiate an authorized non-VBx pipeline (e.g. 3.1) without unused community-1 PLDA."""
        import yaml
        from huggingface_hub import hf_hub_download
        from pyannote.audio.core.plda import PLDA  # type: ignore[import-untyped]
        from pyannote.audio.pipelines import SpeakerDiarization  # type: ignore[import-untyped]

        cfg_path = hf_hub_download(self.model_id, "config.yaml", token=token)
        cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        pipe_params = dict(cfg.get("pipeline", {}).get("params", {}))
        if pipe_params.get("clustering") == "VBxClustering":
            raise RuntimeError(
                f"Pipeline '{self.model_id}' uses VBxClustering and requires PLDA access."
            )
        # Non-VBx clustering (e.g. AgglomerativeClustering) never invokes PLDA.
        pipe_params["plda"] = object.__new__(PLDA)
        pipe_params["token"] = token
        pipeline = SpeakerDiarization(**pipe_params)
        if cfg.get("params"):
            pipeline.instantiate(cfg["params"])
        return pipeline

    def embed_waveform(self, clip_16k: np.ndarray) -> np.ndarray:
        """Compute L2-normalized WeSpeaker embedding for a 16kHz float32 mono speech clip."""
        import torch

        pipeline = self._ensure_loaded()
        emb_fn = getattr(pipeline, "_embedding", None)
        if emb_fn is None:
            raise RuntimeError("Loaded pyannote pipeline does not expose `_embedding`.")
        arr = np.ascontiguousarray(clip_16k, dtype=np.float32)
        if len(arr) < 6400:
            arr = np.pad(arr, (0, 6400 - len(arr)))
        vec = np.asarray(emb_fn(torch.from_numpy(arr)[None, None, :])[0], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def diarize_waveform(
        self,
        mono_16k: np.ndarray,
        *,
        sample_rate: int = ASR_SAMPLE_RATE,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[SpeakerTurn]:
        """Run diarization directly on an in-memory 16kHz float32 mono waveform."""
        import torch

        pipeline = self._ensure_loaded()
        waveform = torch.from_numpy(np.ascontiguousarray(mono_16k, dtype=np.float32)).unsqueeze(0)
        audio_input = {"waveform": waveform, "sample_rate": sample_rate}
        kwargs: dict[str, Any] = {}
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        try:
            output = pipeline(audio_input, **kwargs)
        except Exception:
            if self._device == "mps":
                pipeline.to(torch.device("cpu"))
                self._device = "cpu"
                output = pipeline(audio_input, **kwargs)
            else:
                raise

        annotation = getattr(output, "speaker_diarization", output)
        turns: list[SpeakerTurn] = []
        for turn, _track, speaker in annotation.itertracks(yield_label=True):
            if float(turn.end) > float(turn.start):
                turns.append(
                    SpeakerTurn(
                        start_sec=float(turn.start),
                        end_sec=float(turn.end),
                        speaker_id=str(speaker),
                    )
                )
        return _normalize_speaker_turns(turns)

    def unload(self) -> None:
        self._pipeline = None
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass


def _pick_speaker_for_span(
    start: float,
    end: float,
    diar_turns: list[SpeakerTurn],
    *,
    fallback: str = "SPEAKER_00",
    max_nearest_gap: float = 0.75,
) -> str:
    """Assign speaker by maximum overlap duration, falling back to nearest turn."""
    if not diar_turns:
        return fallback
    eff_end = max(end, start + 1e-3)
    overlaps: dict[str, float] = {}
    for t in diar_turns:
        if t.end_sec <= start:
            continue
        if t.start_sec >= eff_end:
            break
        ov = min(eff_end, t.end_sec) - max(start, t.start_sec)
        if ov > 0:
            overlaps[t.speaker_id] = overlaps.get(t.speaker_id, 0.0) + ov
    if overlaps:
        return max(overlaps.items(), key=lambda kv: kv[1])[0]

    mid = 0.5 * (start + eff_end)
    best_spk = fallback
    best_dist = max_nearest_gap
    for t in diar_turns:
        if mid < t.start_sec:
            dist = t.start_sec - mid
        elif mid > t.end_sec:
            dist = mid - t.end_sec
        else:
            dist = 0.0
        if dist < best_dist:
            best_dist = dist
            best_spk = t.speaker_id
    return best_spk


def _smooth_word_speakers(
    words: list[WordTimestamp],
    speakers: list[str],
    *,
    max_flicker_sec: float = 0.30,
) -> list[str]:
    """Suppress isolated 1-word speaker flickers sandwiched between identical speakers."""
    if len(speakers) < 3:
        return speakers
    smoothed = list(speakers)
    for i in range(1, len(smoothed) - 1):
        if smoothed[i - 1] == smoothed[i + 1] and smoothed[i] != smoothed[i - 1]:
            dur = max(0.0, words[i].end_sec - words[i].start_sec)
            if dur <= max_flicker_sec:
                smoothed[i] = smoothed[i - 1]
    return smoothed


def align_segments_with_diarization(
    raw_segments: list[dict[str, Any]],
    diar_turns: list[SpeakerTurn],
    *,
    language: str = "zh",
    max_pause_split_sec: float = 0.85,
) -> list[Segment]:
    """Convert raw ASR segments + optional speaker turns into clean diarized `Segment`s."""
    sorted_turns = _normalize_speaker_turns(diar_turns) if diar_turns else []
    aligned: list[Segment] = []

    for raw in raw_segments:
        text = _to_simplified_zh(str(raw.get("text", "")).strip(), language)
        if not text:
            continue
        no_speech = float(raw.get("no_speech_prob", 0.0) or 0.0)
        comp_ratio = float(raw.get("compression_ratio", 0.0) or 0.0)
        if no_speech > 0.85 and comp_ratio > 2.4:
            continue

        seg_start = max(0.0, float(raw.get("start", 0.0)))
        seg_end = max(seg_start + 0.05, float(raw.get("end", seg_start + 0.05)))
        seg_fallback_spk = _pick_speaker_for_span(seg_start, seg_end, sorted_turns)

        raw_words = raw.get("words") or []
        parsed_words: list[WordTimestamp] = []
        for w in raw_words:
            w_text = _to_simplified_zh(str(w.get("word", "")), language)
            if not w_text.strip():
                continue
            ws = max(0.0, float(w.get("start", seg_start)))
            we = max(ws, float(w.get("end", ws)))
            prob = w.get("probability")
            conf = float(min(1.0, max(0.0, prob))) if prob is not None else None
            parsed_words.append(
                WordTimestamp(
                    word=w_text,
                    start_sec=round(ws, 3),
                    end_sec=round(we, 3),
                    confidence=round(conf, 4) if conf is not None else None,
                )
            )

        if not parsed_words:
            aligned.append(
                Segment(
                    segment_id="",
                    start_sec=round(seg_start, 3),
                    end_sec=round(seg_end, 3),
                    text=text,
                    speaker_id=seg_fallback_spk,
                    language=language,
                )
            )
            continue

        word_spks = [
            _pick_speaker_for_span(w.start_sec, w.end_sec, sorted_turns, fallback=seg_fallback_spk)
            for w in parsed_words
        ]
        word_spks = _smooth_word_speakers(parsed_words, word_spks)

        groups: list[tuple[str, list[WordTimestamp]]] = []
        cur_spk = word_spks[0]
        cur_words: list[WordTimestamp] = [parsed_words[0]]
        for w, spk in zip(parsed_words[1:], word_spks[1:], strict=True):
            gap = w.start_sec - cur_words[-1].end_sec
            if spk != cur_spk or gap >= max_pause_split_sec:
                groups.append((cur_spk, cur_words))
                cur_spk = spk
                cur_words = [w]
            else:
                cur_words.append(w)
        groups.append((cur_spk, cur_words))

        for spk, grp in groups:
            grp_text = "".join(w.word for w in grp).strip()
            if not grp_text:
                continue
            g_start = grp[0].start_sec
            g_end = max(g_start + 0.05, grp[-1].end_sec)
            confs = [w.confidence for w in grp if w.confidence is not None]
            avg_conf = round(float(sum(confs) / len(confs)), 4) if confs else None
            aligned.append(
                Segment(
                    segment_id="",
                    start_sec=round(g_start, 3),
                    end_sec=round(g_end, 3),
                    text=grp_text,
                    speaker_id=spk,
                    language=language,
                    confidence=avg_conf,
                    words=grp,
                )
            )

    aligned.sort(key=lambda s: (s.start_sec, s.end_sec))
    numbered: list[Segment] = []
    for idx, seg in enumerate(aligned, start=1):
        numbered.append(seg.model_copy(update={"segment_id": f"seg_{idx:04d}"}))
    return numbered


def refine_speakers_with_wespeaker(
    segments: list[Segment],
    mono_16k: np.ndarray,
    diarizer: PyannoteDiarizer,
    *,
    cos_dist_threshold: float = 0.45,
    max_studio_intra_dist: float = 0.40,
    anchor_min_sec: float = 2.0,
    min_cluster_dur_sec: float = 2.5,
) -> list[Segment]:
    """Self-calibrating WeSpeaker utterance re-clustering for rapid studio/drama jump cuts.

    Computes median half-to-half intra-utterance cosine distance (`d_intra`) to detect room
    acoustics automatically:
    - Clean studio/short-drama audio (`d_intra <= 0.45`): re-clusters anchor utterances via
      WeSpeaker embeddings, fixing Pyannote 10s-window jump-cut merges.
    - Reverberant far-field rooms (`d_intra > 0.45`): preserves Pyannote's global clustering.
    """
    if len(segments) < 2:
        return segments

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import cdist

    total_samples = len(mono_16k)
    all_embs: list[np.ndarray] = []
    anchor_idx: list[int] = []
    anchor_embs: list[np.ndarray] = []
    intra_dists: list[float] = []

    for i, seg in enumerate(segments):
        i0 = max(0, min(total_samples - 1, int(round(seg.start_sec * ASR_SAMPLE_RATE))))
        i1 = max(i0 + 1, min(total_samples, int(round(seg.end_sec * ASR_SAMPLE_RATE))))
        clip = mono_16k[i0:i1]
        emb = diarizer.embed_waveform(clip)
        if np.any(np.isnan(emb)):
            return segments
        all_embs.append(emb)
        if seg.duration_sec >= anchor_min_sec:
            anchor_idx.append(i)
            anchor_embs.append(emb)
        if seg.duration_sec >= 2.8 and len(clip) >= int(2.8 * ASR_SAMPLE_RATE):
            mid = len(clip) // 2
            e1 = diarizer.embed_waveform(clip[:mid])
            e2 = diarizer.embed_waveform(clip[mid:])
            if not (np.any(np.isnan(e1)) or np.any(np.isnan(e2))):
                intra_dists.append(float(1.0 - np.dot(e1, e2)))

    if len(anchor_embs) < 2:
        return segments

    d_intra = float(np.median(intra_dists)) if intra_dists else 0.25
    if d_intra > max_studio_intra_dist:
        # High room reverberation / far-field audio: defer to Pyannote's multi-chunk clustering
        return segments

    anchor_mat = np.asarray(anchor_embs, dtype=np.float64)
    z_tree = linkage(anchor_mat, method="average", metric="cosine")
    a_labels = fcluster(z_tree, t=cos_dist_threshold, criterion="distance")

    centroids: list[np.ndarray] = []
    for cl_id in sorted(set(a_labels)):
        member_seg_idxs = [anchor_idx[k] for k, lab in enumerate(a_labels) if lab == cl_id]
        tot_dur = sum(segments[idx].duration_sec for idx in member_seg_idxs)
        if tot_dur >= min_cluster_dur_sec or len(set(a_labels)) == 1:
            c_vec = np.mean(
                [anchor_embs[k] for k, lab in enumerate(a_labels) if lab == cl_id],
                axis=0,
            )
            c_norm = float(np.linalg.norm(c_vec))
            if c_norm > 1e-12:
                centroids.append(c_vec / c_norm)

    if not centroids:
        return segments

    dists = cdist(np.asarray(all_embs, dtype=np.float64), np.asarray(centroids), metric="cosine")
    raw_assigned = np.argmin(dists, axis=1)

    # Renumber chronologically by first appearance
    remap: dict[int, str] = {}
    refined: list[Segment] = []
    for seg, cl_idx in zip(segments, raw_assigned, strict=True):
        c_int = int(cl_idx)
        if c_int not in remap:
            remap[c_int] = f"SPEAKER_{len(remap):02d}"
        refined.append(seg.model_copy(update={"speaker_id": remap[c_int]}))
    return refined


def _estimate_clip_snr_db(samples: np.ndarray, *, sample_rate: int = REF_SAMPLE_RATE) -> float:
    """Estimate active-speech vs noise-floor SNR in dB using 30ms frame RMS percentiles."""
    frame_len = max(1, int(sample_rate * 0.03))
    n_frames = len(samples) // frame_len
    if n_frames < 4:
        rms = float(np.sqrt(np.mean(samples**2) + 1e-12))
        return round(float(20.0 * np.log10(max(rms, 1e-6) / 1e-4)), 1)
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    sig_p90 = float(np.percentile(rms, 90))
    noise_p10 = float(np.percentile(rms, 10))
    snr = 20.0 * np.log10((sig_p90 + 1e-6) / (noise_p10 + 1e-6))
    return round(float(np.clip(snr, 0.0, 45.0)), 1)


def extract_speaker_refs(
    vocals_audio: Path,
    segments: list[Segment],
    output_dir: Path,
    *,
    target_duration_sec: float = 9.0,
    max_duration_sec: float = 12.0,
    pad_silence_sec: float = 0.15,
) -> list[SpeakerRef]:
    """Extract clean non-overlapping 6–12s reference WAVs per speaker for voice cloning."""
    if not segments:
        return []

    audio_48k = decode_mono_f32(vocals_audio, sample_rate=REF_SAMPLE_RATE)
    total_samples = len(audio_48k)
    if total_samples == 0:
        return []

    non_overlapping: set[str] = set()
    for seg in segments:
        has_overlap = any(
            other.speaker_id != seg.speaker_id
            and other.start_sec < seg.end_sec
            and other.end_sec > seg.start_sec
            for other in segments
        )
        if not has_overlap:
            non_overlapping.add(seg.segment_id)

    by_speaker: dict[str, list[Segment]] = {}
    for seg in segments:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    refs_dir = output_dir / "speaker_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    pad_samples = np.zeros(int(REF_SAMPLE_RATE * pad_silence_sec), dtype=np.float32)

    speaker_refs: list[SpeakerRef] = []
    for spk_id in sorted(by_speaker):
        spk_segs = by_speaker[spk_id]
        clean_segs = [s for s in spk_segs if s.segment_id in non_overlapping]
        pool = clean_segs if clean_segs else spk_segs

        scored: list[tuple[float, Segment, np.ndarray]] = []
        for s in pool:
            i0 = max(0, min(total_samples, int(round(s.start_sec * REF_SAMPLE_RATE))))
            i1 = max(i0, min(total_samples, int(round(s.end_sec * REF_SAMPLE_RATE))))
            if i1 - i0 < int(REF_SAMPLE_RATE * 0.25):
                continue
            clip = audio_48k[i0:i1]
            rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
            if rms < 0.005:
                continue
            dur = len(clip) / float(REF_SAMPLE_RATE)
            peak = float(np.max(np.abs(clip)))
            dur_score = min(dur, 8.0) - max(0.0, dur - 10.0) * 0.5
            clip_penalty = 0.5 if peak > 0.98 else 1.0
            score = dur_score * (0.5 + min(rms, 0.25) * 4.0) * clip_penalty
            scored.append((score, s, clip))

        if not scored:
            longest = max(spk_segs, key=lambda x: x.duration_sec)
            i0 = max(0, min(total_samples - 1, int(round(longest.start_sec * REF_SAMPLE_RATE))))
            i1 = max(i0 + 1, min(total_samples, int(round(longest.end_sec * REF_SAMPLE_RATE))))
            scored.append((1.0, longest, audio_48k[i0:i1]))

        scored.sort(key=lambda item: item[0], reverse=True)

        chosen_clips: list[np.ndarray] = []
        chosen_ids: list[str] = []
        chosen_texts: list[str] = []
        acc_sec = 0.0
        for _score, seg, clip in scored:
            clip_dur = len(clip) / float(REF_SAMPLE_RATE)
            if chosen_clips and acc_sec >= target_duration_sec:
                break
            if chosen_clips and acc_sec + clip_dur > max_duration_sec:
                if acc_sec >= 4.0:
                    continue
                remaining = int((max_duration_sec - acc_sec) * REF_SAMPLE_RATE)
                if remaining > int(REF_SAMPLE_RATE * 0.5):
                    clip = clip[:remaining]
                    clip_dur = len(clip) / float(REF_SAMPLE_RATE)
                else:
                    continue
            if not chosen_clips and clip_dur > max_duration_sec:
                clip = clip[: int(max_duration_sec * REF_SAMPLE_RATE)]
                clip_dur = len(clip) / float(REF_SAMPLE_RATE)

            chosen_clips.append(clip)
            chosen_ids.append(seg.segment_id)
            chosen_texts.append(seg.text)
            acc_sec += clip_dur

        pieces: list[np.ndarray] = []
        for idx, clip in enumerate(chosen_clips):
            if idx > 0 and len(pad_samples) > 0:
                pieces.append(pad_samples)
            pieces.append(clip)
        joined = np.concatenate(pieces)
        ref_wav = _write_mono_wav(refs_dir / f"{spk_id}.wav", joined, sample_rate=REF_SAMPLE_RATE)
        actual_dur = round(len(joined) / float(REF_SAMPLE_RATE), 3)
        est_snr = _estimate_clip_snr_db(joined, sample_rate=REF_SAMPLE_RATE)
        speaker_refs.append(
            SpeakerRef(
                speaker_id=spk_id,
                audio_path=str(ref_wav),
                duration_sec=max(0.05, actual_dur),
                source_segment_ids=chosen_ids,
                estimated_snr_db=est_snr,
                reference_text=" ".join(chosen_texts).strip() or None,
            )
        )
    return speaker_refs


def _match_token_in_text(
    text: str, lower_text: str, tok: str, cursor: int
) -> tuple[int, int] | None:
    """Find `tok` in `text` near `cursor`, tolerating case & contraction/hyphen drift."""
    win_end = min(len(text), cursor + max(32, len(tok) * 4 + 16))
    pos = text.find(tok, cursor, win_end)
    if pos != -1:
        return pos, pos + len(tok)

    low_tok = tok.lower()
    pos = lower_text.find(low_tok, cursor, win_end)
    if pos != -1:
        return pos, pos + len(tok)

    tok_alnum = "".join(ch for ch in low_tok if ch.isalnum())
    if not tok_alnum:
        return None

    for start_idx in range(cursor, win_end):
        if not lower_text[start_idx].isalnum() or lower_text[start_idx] != tok_alnum[0]:
            continue
        buf: list[str] = []
        j = start_idx
        while j < win_end:
            ch = lower_text[j]
            if ch.isalnum():
                buf.append(ch)
                cur_str = "".join(buf)
                if cur_str == tok_alnum:
                    return start_idx, j + 1
                if not tok_alnum.startswith(cur_str):
                    break
            elif ch not in {"'", "\u2019", "-", "."}:
                break
            j += 1
    return None


def _is_sentence_boundary(prev_word: str, next_word: str) -> bool:
    """Return True if `prev_word` ends a real sentence (ignoring abbreviations & decimals)."""
    s = prev_word.strip().rstrip("\"'”’）)]")
    if not s:
        return False
    if s.endswith(("。", "！", "？", "!", "?")):
        return True
    if s.endswith("."):
        if re.search(r"\d\.$", s) and next_word.lstrip()[:1].isdigit():
            return False
        token = s.split()[-1].lower()
        if _DOTTED_INITIALISM_RE.search(token):
            return False
        stem = token[:-1].lstrip("\"'“‘（([")
        if stem in _ABBREV_STEMS or (len(stem) == 1 and stem.isalpha()):
            return False
        return True
    return False


def _reattach_punctuation_to_aligned(
    punctuated_text: str,
    aligned_items: list[Any],
    *,
    time_offset_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Map ForcedAligner token timestamps back onto punctuated text and split into sentences."""
    if not aligned_items:
        return []

    words: list[dict[str, Any]] = []
    cursor = 0
    src_len = len(punctuated_text)
    lower_text = punctuated_text.lower()
    for item in aligned_items:
        tok = str(getattr(item, "text", "")).strip()
        if not tok:
            continue
        start_t = round(max(0.0, float(getattr(item, "start_time", 0.0)) + time_offset_sec), 3)
        end_t = round(max(start_t, float(getattr(item, "end_time", start_t)) + time_offset_sec), 3)
        matched = _match_token_in_text(punctuated_text, lower_text, tok, cursor)
        if matched is not None:
            pos, end_pos = matched
            prefix = punctuated_text[cursor:pos]
            surface = punctuated_text[pos:end_pos]
            if prefix and words:
                words[-1]["word"] += prefix
            elif prefix:
                surface = prefix + surface
            cursor = end_pos
            out_tok = surface
        else:
            out_tok = tok
            if (
                words
                and tok[0].isascii()
                and tok[0].isalnum()
                and not str(words[-1]["word"]).endswith((" ", "\t"))
            ):
                out_tok = " " + tok

        words.append({"word": out_tok, "start": start_t, "end": end_t, "probability": 0.98})

    if not words:
        return []

    if cursor < src_len:
        tail = punctuated_text[cursor:]
        if len(tail) <= 12 or not any(ch.isalnum() for ch in tail):
            words[-1]["word"] += tail

    # Split into natural sentences at sentence-ending punctuation or clear pauses (>= 0.85s)
    segments: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = [words[0]]
    for w in words[1:]:
        prev = cur[-1]
        gap = float(w["start"]) - float(prev["end"])
        if _is_sentence_boundary(str(prev["word"]), str(w["word"])) or gap >= 0.85:
            segments.append(
                {
                    "start": float(cur[0]["start"]),
                    "end": max(float(cur[0]["start"]) + 0.05, float(cur[-1]["end"])),
                    "text": "".join(str(x["word"]) for x in cur).strip(),
                    "words": cur,
                }
            )
            cur = [w]
        else:
            cur.append(w)
    segments.append(
        {
            "start": float(cur[0]["start"]),
            "end": max(float(cur[0]["start"]) + 0.05, float(cur[-1]["end"])),
            "text": "".join(str(x["word"]) for x in cur).strip(),
            "words": cur,
        }
    )
    return segments


class MLXWhisperTranscriber(BaseTranscriber):
    """Apple Silicon MLX Whisper ASR + Pyannote VAD chunking + self-calibrating WeSpeaker."""

    def __init__(
        self,
        *,
        provider_name: str = "mlx_whisper",
        model_repo: str | None = None,
        hf_token: str | None = None,
        initial_prompt: str | None = None,
        condition_on_previous_text: bool = False,
        vad_chunking: bool = True,
        diarizer: PyannoteDiarizer | None = None,
    ) -> None:
        self.name = provider_name
        default_repo = (
            get_settings().whisper_model
            if provider_name == "mlx_whisper"
            else DEFAULT_WHISPER_REPOS.get(provider_name, DEFAULT_WHISPER_REPOS["mlx_whisper"])
        )
        self.model_repo = model_repo or default_repo
        self.hf_token = hf_token
        self.initial_prompt = initial_prompt
        self.condition_on_previous_text = condition_on_previous_text
        self.vad_chunking = vad_chunking
        self._diarizer = diarizer

    def _get_diarizer(self) -> PyannoteDiarizer:
        if self._diarizer is None:
            self._diarizer = PyannoteDiarizer(hf_token=self.hf_token)
        return self._diarizer

    def unload(self) -> None:
        """Explicitly release cached Whisper MLX weights and Pyannote pipeline."""
        if self._diarizer is not None:
            self._diarizer.unload()
        try:
            import mlx_whisper.transcribe as mt  # type: ignore[import-untyped]

            if hasattr(mt, "ModelHolder"):
                mt.ModelHolder.model = None
                mt.ModelHolder.model_path = None
        except Exception:
            pass
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-untyped]

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def _transcribe_slice(
        self,
        mlx_whisper_mod: Any,
        audio_slice: np.ndarray,
        *,
        time_offset_sec: float,
        language: str | None,
        prompt: str | None,
    ) -> tuple[list[dict[str, Any]], str]:
        decode_kwargs: dict[str, Any] = {
            "path_or_hf_repo": self.model_repo,
            "word_timestamps": True,
            "condition_on_previous_text": self.condition_on_previous_text,
            "verbose": False,
        }
        if language:
            decode_kwargs["language"] = language
        if prompt:
            decode_kwargs["initial_prompt"] = prompt

        raw_result = mlx_whisper_mod.transcribe(audio_slice, **decode_kwargs)
        detected_lang = str(raw_result.get("language") or language or "zh")
        shifted: list[dict[str, Any]] = []
        for seg in raw_result.get("segments") or []:
            s_copy = dict(seg)
            s_copy["start"] = round(float(seg.get("start", 0.0)) + time_offset_sec, 3)
            s_copy["end"] = round(float(seg.get("end", 0.0)) + time_offset_sec, 3)
            if seg.get("words"):
                s_copy["words"] = [
                    {
                        **w,
                        "start": round(float(w.get("start", 0.0)) + time_offset_sec, 3),
                        "end": round(float(w.get("end", 0.0)) + time_offset_sec, 3),
                    }
                    for w in seg["words"]
                ]
            shifted.append(s_copy)
        return shifted, detected_lang

    def transcribe(
        self,
        vocals_audio: Path,
        output_dir: Path,
        *,
        language: str | None = "zh",
        diarize: bool = True,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> TranscriptDoc:
        t0 = time.perf_counter()
        in_path = vocals_audio.resolve()
        if not in_path.exists():
            raise FileNotFoundError(f"Vocals audio not found: {in_path}")

        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            import mlx_whisper  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "mlx-whisper is not installed. Run `uv sync --extra transcribe`."
            ) from exc

        mono_16k = decode_mono_f32(in_path, sample_rate=ASR_SAMPLE_RATE)
        duration_sec = round(len(mono_16k) / float(ASR_SAMPLE_RATE), 4)

        diar_turns: list[SpeakerTurn] = []
        diarizer: PyannoteDiarizer | None = None
        if diarize:
            diarizer = self._get_diarizer()
            diar_turns = diarizer.diarize_waveform(
                mono_16k,
                sample_rate=ASR_SAMPLE_RATE,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
            write_rttm(diar_turns, out_dir / "diarization.rttm", file_id=in_path.stem)

        validated_lang = validate_supported_lang(language, default="zh", allow_auto=True)
        eff_lang = None if validated_lang == "auto" else validated_lang
        prompt = self.initial_prompt
        if prompt is None and eff_lang == "zh":
            prompt = DEFAULT_ZH_INITIAL_PROMPT

        raw_segments: list[dict[str, Any]] = []
        detected_lang = eff_lang or "zh"
        if self.vad_chunking and diar_turns:
            chunks = build_vad_chunks(diar_turns, duration_sec)
            for c_start, c_end in chunks:
                i0 = max(0, int(round(c_start * ASR_SAMPLE_RATE)))
                i1 = min(len(mono_16k), int(round(c_end * ASR_SAMPLE_RATE)))
                if i1 - i0 < int(0.15 * ASR_SAMPLE_RATE):
                    continue
                slice_segs, detected_lang = self._transcribe_slice(
                    mlx_whisper,
                    mono_16k[i0:i1],
                    time_offset_sec=c_start,
                    language=eff_lang,
                    prompt=prompt,
                )
                raw_segments.extend(slice_segs)
        else:
            raw_segments, detected_lang = self._transcribe_slice(
                mlx_whisper,
                mono_16k,
                time_offset_sec=0.0,
                language=eff_lang,
                prompt=prompt,
            )

        norm_detected = normalize_lang_code(detected_lang, default="zh")
        segments = align_segments_with_diarization(
            raw_segments,
            diar_turns,
            language=norm_detected,
        )
        if diarize and diarizer is not None and min_speakers is None and max_speakers is None:
            segments = refine_speakers_with_wespeaker(segments, mono_16k, diarizer)

        speaker_refs = extract_speaker_refs(in_path, segments, out_dir)

        elapsed = round(time.perf_counter() - t0, 3)
        provider_tag = f"{self.name}:{self.model_repo}" + ("+pyannote3.1" if diarize else "")
        doc = TranscriptDoc(
            provider=provider_tag,
            source_audio_path=str(in_path),
            language=norm_detected,
            duration_sec=duration_sec,
            segments=segments,
            speaker_refs=speaker_refs,
            elapsed_sec=elapsed,
        )
        (out_dir / "transcript.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        return doc


class Qwen3ASRTranscriber(BaseTranscriber):
    """Alibaba Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B (MLX) + Pyannote 3.1 diarization."""

    def __init__(
        self,
        *,
        provider_name: str = "qwen3_asr",
        model_repo: str | None = None,
        aligner_repo: str | None = None,
        hf_token: str | None = None,
        hotwords: list[str] | None = None,
        diarizer: PyannoteDiarizer | None = None,
    ) -> None:
        self.name = provider_name
        self.model_repo = model_repo or DEFAULT_QWEN3_ASR_REPO
        self.aligner_repo = aligner_repo or DEFAULT_QWEN3_ALIGNER_REPO
        self.hf_token = hf_token
        self.hotwords = hotwords
        self._diarizer = diarizer
        self._asr_model: Any | None = None
        self._aligner_model: Any | None = None

    def _get_diarizer(self) -> PyannoteDiarizer:
        if self._diarizer is None:
            self._diarizer = PyannoteDiarizer(hf_token=self.hf_token)
        return self._diarizer

    def _ensure_models_loaded(self) -> tuple[Any, Any]:
        try:
            from mlx_audio.stt import load as stt_load  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "mlx-audio is not installed. Run `uv sync --extra transcribe`."
            ) from exc

        if self._asr_model is None:
            self._asr_model = stt_load(self.model_repo)
        if self._aligner_model is None:
            self._aligner_model = stt_load(self.aligner_repo)
        return self._asr_model, self._aligner_model

    def unload(self) -> None:
        """Release Qwen3-ASR, Qwen3-ForcedAligner, and Pyannote from unified memory."""
        self._asr_model = None
        self._aligner_model = None
        if self._diarizer is not None:
            self._diarizer.unload()
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-untyped]

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def transcribe(
        self,
        vocals_audio: Path,
        output_dir: Path,
        *,
        language: str | None = "zh",
        diarize: bool = True,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> TranscriptDoc:
        t0 = time.perf_counter()
        in_path = vocals_audio.resolve()
        if not in_path.exists():
            raise FileNotFoundError(f"Vocals audio not found: {in_path}")

        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        mono_16k = decode_mono_f32(in_path, sample_rate=ASR_SAMPLE_RATE)
        duration_sec = round(len(mono_16k) / float(ASR_SAMPLE_RATE), 4)

        diar_turns: list[SpeakerTurn] = []
        diarizer: PyannoteDiarizer | None = None
        if diarize:
            diarizer = self._get_diarizer()
            diar_turns = diarizer.diarize_waveform(
                mono_16k,
                sample_rate=ASR_SAMPLE_RATE,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
            write_rttm(diar_turns, out_dir / "diarization.rttm", file_id=in_path.stem)

        asr_model, aligner_model = self._ensure_models_loaded()
        norm_lang = validate_supported_lang(language, default="zh")
        qwen_lang = _QWEN_LANG_MAP[norm_lang]
        chunks = build_vad_chunks(diar_turns, duration_sec, max_chunk_sec=24.0)

        raw_segments: list[dict[str, Any]] = []
        for c_start, c_end in chunks:
            i0 = max(0, int(round(c_start * ASR_SAMPLE_RATE)))
            i1 = min(len(mono_16k), int(round(c_end * ASR_SAMPLE_RATE)))
            if i1 - i0 < int(0.15 * ASR_SAMPLE_RATE):
                continue
            chunk_audio = mono_16k[i0:i1]
            stt_out = asr_model.generate(
                chunk_audio,
                language=qwen_lang,
                temperature=0.0,
                hotwords=self.hotwords,
                verbose=False,
            )
            text = _to_simplified_zh(str(getattr(stt_out, "text", "")).strip(), norm_lang)
            if not text:
                continue
            align_res = aligner_model.generate(chunk_audio, text, language=qwen_lang)
            items = list(getattr(align_res, "items", []) or [])
            if items:
                raw_segments.extend(
                    _reattach_punctuation_to_aligned(text, items, time_offset_sec=c_start)
                )
            else:
                raw_segments.append(
                    {"start": c_start, "end": max(c_start + 0.05, c_end), "text": text}
                )

        segments = align_segments_with_diarization(
            raw_segments,
            diar_turns,
            language=norm_lang,
        )
        if diarize and diarizer is not None and min_speakers is None and max_speakers is None:
            segments = refine_speakers_with_wespeaker(segments, mono_16k, diarizer)

        speaker_refs = extract_speaker_refs(in_path, segments, out_dir)
        elapsed = round(time.perf_counter() - t0, 3)
        provider_tag = f"{self.name}:{self.model_repo}" + ("+pyannote3.1" if diarize else "")
        doc = TranscriptDoc(
            provider=provider_tag,
            source_audio_path=str(in_path),
            language=norm_lang,
            duration_sec=duration_sec,
            segments=segments,
            speaker_refs=speaker_refs,
            elapsed_sec=elapsed,
        )
        (out_dir / "transcript.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        return doc


TRANSCRIBER_REGISTRY: ProviderRegistry[BaseTranscriber] = ProviderRegistry("transcriber")
for _name, _repo in DEFAULT_WHISPER_REPOS.items():
    TRANSCRIBER_REGISTRY.register(
        _name,
        lambda _n=_name, _r=_repo, **kw: MLXWhisperTranscriber(
            provider_name=_n,
            model_repo=kw.pop("model_repo", _r),
            **kw,
        ),
    )
TRANSCRIBER_REGISTRY.register(
    "qwen3_asr",
    lambda **kw: Qwen3ASRTranscriber(**kw),
)
