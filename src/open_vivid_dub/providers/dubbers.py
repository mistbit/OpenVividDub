"""Pluggable zero-shot voice-cloning TTS providers for Atom 05 (`dub`)."""

from __future__ import annotations

import gc
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from open_vivid_dub.providers.base import BaseDubber, ProviderRegistry
from open_vivid_dub.schemas import DubManifest, DubSegment, SpeakerRef, TranslatedDoc

DEFAULT_QWEN3_TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
DEFAULT_QWEN3_TTS_SMALL_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
DEFAULT_CHATTERBOX_MODEL = "mlx-community/chatterbox-turbo-8bit"

_QWEN3_LANG_MAP: dict[str, str] = {
    "en": "english",
    "zh": "chinese",
    "ja": "japanese",
    "ko": "korean",
    "es": "spanish",
    "fr": "french",
    "de": "german",
    "pt": "portuguese",
    "ru": "russian",
    "it": "italian",
}


def resolve_qwen3_language(lang_code: str) -> str:
    """Map ISO-639-1 language code to Qwen3-TTS full language name."""
    low = (lang_code or "auto").strip().lower()
    return _QWEN3_LANG_MAP.get(low, low)


def trim_and_normalize_waveform(
    audio: np.ndarray,
    sample_rate: int,
    *,
    silence_thresh_db: float = -45.0,
    pad_head_ms: float = 30.0,
    pad_tail_ms: float = 50.0,
    target_peak_db: float = -1.0,
    target_rms_db: float = -20.0,
) -> np.ndarray:
    """Trim leading/trailing silence, apply short edge fades, and prevent digital clipping."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Remove DC offset
    arr = arr - float(np.mean(arr))

    # Trim silence using 10ms RMS envelope so soft consonants are not chopped
    thresh_lin = float(10.0 ** (silence_thresh_db / 20.0))
    win = max(1, int(sample_rate * 0.010))
    active = np.flatnonzero(np.abs(arr) >= thresh_lin)
    if active.size > 0:
        head_pad = int(sample_rate * (pad_head_ms / 1000.0))
        tail_pad = int(sample_rate * (pad_tail_ms / 1000.0))
        i0 = max(0, int(active[0]) - head_pad)
        i1 = min(arr.size, int(active[-1]) + 1 + tail_pad)
        arr = arr[i0:i1].copy()

    # Gentle RMS lift if very quiet, always bounded by peak ceiling (-1.0 dBFS)
    rms = float(np.sqrt(np.mean(arr**2) + 1e-12))
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    max_peak = float(10.0 ** (target_peak_db / 20.0))
    if peak > 1e-6:
        desired_rms = float(10.0 ** (target_rms_db / 20.0))
        gain = min(desired_rms / rms, max_peak / peak)
        # Never attenuate quiet audio below natural level unless peak exceeds ceiling
        if peak > max_peak:
            gain = max_peak / peak
        elif gain < 1.0:
            gain = 1.0
        arr = arr * float(gain)

    # Apply subtle 8ms edge fade-in/out to prevent clicks at splice points
    fade = min(win, arr.size // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]

    return np.clip(arr, -max_peak, max_peak)


def write_pcm16_wav(path: Path, audio: np.ndarray, sample_rate: int) -> float:
    """Write mono 16-bit PCM WAV and return exact duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return float(pcm16.size / max(1, sample_rate))


def assess_segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_duration_sec: float,
    *,
    max_overrun_ratio: float = 1.45,
) -> tuple[bool, str, float]:
    """Check synthesized segment for dead/silent audio or runaway hallucination."""
    if audio.size == 0:
        return False, "empty audio", 0.0
    dur = float(audio.size / max(1, sample_rate))
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(audio**2) + 1e-12)))
    if dur < 0.15 or rms_db < -45.0:
        return False, f"dead/silent audio (dur={dur:.2f}s, rms={rms_db:.1f}dBFS)", dur
    max_dur = max(target_duration_sec * max_overrun_ratio, target_duration_sec + 2.5)
    if dur > max_dur:
        return False, f"runaway duration ({dur:.2f}s > {max_dur:.2f}s)", dur
    return True, "ok", dur


def _resolve_speaker_ref(
    speaker_id: str,
    refs_by_id: dict[str, SpeakerRef],
    fallback_ref: SpeakerRef | None,
) -> SpeakerRef | None:
    if speaker_id in refs_by_id:
        return refs_by_id[speaker_id]
    return fallback_ref


def _concat_generation_chunks(gen: Any) -> tuple[np.ndarray, int]:
    """Collect audio chunks yielded by an `mlx-audio` TTS generator into a 1D float32 array."""
    chunks: list[np.ndarray] = []
    sr = 24000
    for item in gen:
        audio = getattr(item, "audio", None)
        if audio is None:
            continue
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            chunks.append(arr)
        item_sr = getattr(item, "sample_rate", None)
        if item_sr:
            sr = int(item_sr)
    if not chunks:
        return np.zeros(0, dtype=np.float32), sr
    return np.concatenate(chunks, axis=0), sr


def _load_mlx_tts_model(model_id: str, max_attempts: int = 3) -> Any:
    """Load an `mlx-audio` TTS model with retry tolerance for transient HF network drops."""
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "mlx-audio is required for local MLX dubbing. Run `uv sync --extra transcribe`."
        ) from exc

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return load_model(model_id)
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(2.0 * attempt)
                continue
            raise
    raise RuntimeError(f"Failed to load MLX TTS model '{model_id}': {last_err}")


def _release_mlx_memory() -> None:
    gc.collect()
    try:
        import mlx.core as mx  # type: ignore[import-untyped]

        mx.clear_cache()
    except Exception:
        pass


class _BaseMLXDubber(BaseDubber):
    """Shared synthesis loop, acoustic post-processing, and sanity retry logic for MLX dubbers."""

    def __init__(
        self,
        *,
        provider_name: str,
        model_id: str,
        max_retries: int = 2,
        synth_fn: Any | None = None,
    ) -> None:
        self.name = provider_name
        self.model_id = model_id
        self.max_retries = max(0, max_retries)
        self._synth_fn = synth_fn
        self._model: Any | None = None
        self._ref_audio_cache: dict[str, Any] = {}
        self.progress_callback: Any | None = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = _load_mlx_tts_model(self.model_id)
        return self._model

    def release(self) -> None:
        self._model = None
        self._ref_audio_cache.clear()
        _release_mlx_memory()

    def _synthesize_once(
        self,
        text: str,
        *,
        target_lang: str,
        target_duration_sec: float,
        speaker_ref: SpeakerRef | None,
        emotion: str | None,
        attempt: int,
    ) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def dub(
        self,
        translated: TranslatedDoc,
        speaker_refs: list[SpeakerRef],
        output_dir: Path,
    ) -> DubManifest:
        t0 = time.perf_counter()
        out_dir = output_dir.resolve()
        segs_dir = out_dir / "segments"
        segs_dir.mkdir(parents=True, exist_ok=True)

        refs_by_id = {r.speaker_id: r for r in speaker_refs if Path(r.audio_path).exists()}
        fallback_ref = next(iter(refs_by_id.values()), None)
        dub_segments: list[DubSegment] = []
        valid_segs = [s for s in translated.segments if s.translated_text.strip()]
        total_segs = len(valid_segs)

        for idx, seg in enumerate(valid_segs, start=1):
            txt = seg.translated_text.strip()
            ref = _resolve_speaker_ref(seg.speaker_id, refs_by_id, fallback_ref)
            target_dur = max(0.3, seg.target_duration_sec or (seg.end_sec - seg.start_sec))

            best_audio: np.ndarray | None = None
            best_sr = 24000
            best_score = float("inf")
            retries_used = 0

            for attempt in range(self.max_retries + 1):
                if self._synth_fn is not None:
                    raw_audio, sr = self._synth_fn(
                        txt,
                        seg.speaker_id,
                        ref,
                        target_dur,
                        attempt,
                    )
                else:
                    raw_audio, sr = self._synthesize_once(
                        txt,
                        target_lang=translated.target_lang,
                        target_duration_sec=target_dur,
                        speaker_ref=ref,
                        emotion=seg.emotion,
                        attempt=attempt,
                    )
                clean_audio = trim_and_normalize_waveform(raw_audio, sr)
                ok, _reason, actual_dur = assess_segment_audio(clean_audio, sr, target_dur)

                # Prefer valid segments whose duration is closest to target_dur
                dur_err = abs(actual_dur - target_dur)
                score = dur_err if ok else (1000.0 + dur_err)
                if score < best_score and clean_audio.size > 0:
                    best_audio = clean_audio
                    best_sr = sr
                    best_score = score

                if ok:
                    retries_used = attempt
                    break
                retries_used = attempt

            if best_audio is None or best_audio.size == 0:
                # Guarantee non-zero WAV write so downstream evaluator catches dead audio cleanly
                best_audio = np.zeros(int(best_sr * 0.1), dtype=np.float32)

            wav_path = segs_dir / f"{seg.segment_id}.wav"
            actual_dur = write_pcm16_wav(wav_path, best_audio, best_sr)
            dub_segments.append(
                DubSegment(
                    segment_id=seg.segment_id,
                    speaker_id=seg.speaker_id,
                    text=txt,
                    target_start_sec=seg.start_sec,
                    target_end_sec=seg.end_sec,
                    audio_path=str(wav_path),
                    actual_duration_sec=round(max(0.01, actual_dur), 4),
                    sample_rate=best_sr,
                    provider=f"{self.name}:{self.model_id}",
                    retry_count=retries_used,
                )
            )
            if self.progress_callback is not None:
                try:
                    self.progress_callback(idx, total_segs, seg.segment_id)
                except Exception:
                    pass

        elapsed = round(time.perf_counter() - t0, 3)
        return DubManifest(
            provider=f"{self.name}:{self.model_id}",
            target_lang=translated.target_lang,
            segments=dub_segments,
            elapsed_sec=elapsed,
            estimated_cost_cny=0.0,
        )


class Qwen3MLXDubber(_BaseMLXDubber):
    """Local Apple Silicon MLX Qwen3-TTS zero-shot cross-lingual voice cloner."""

    def __init__(
        self,
        *,
        provider_name: str = "qwen3_mlx",
        model_id: str = DEFAULT_QWEN3_TTS_MODEL,
        clone_mode: Literal["x_vector", "icl"] = "x_vector",
        max_ref_sec: float = 12.0,
        max_retries: int = 2,
        synth_fn: Any | None = None,
    ) -> None:
        super().__init__(
            provider_name=provider_name,
            model_id=model_id,
            max_retries=max_retries,
            synth_fn=synth_fn,
        )
        self.clone_mode = clone_mode
        self.max_ref_sec = max_ref_sec

    def _load_ref_audio(self, ref_path: str, sample_rate: int) -> Any:
        cache_key = f"{ref_path}@{sample_rate}"
        if cache_key in self._ref_audio_cache:
            return self._ref_audio_cache[cache_key]
        from mlx_audio.utils import load_audio  # type: ignore[import-untyped]

        wav = load_audio(ref_path, sample_rate=sample_rate)
        max_samples = int(self.max_ref_sec * sample_rate)
        if wav.shape[0] > max_samples:
            wav = wav[:max_samples]
        self._ref_audio_cache[cache_key] = wav
        return wav

    def _synthesize_once(
        self,
        text: str,
        *,
        target_lang: str,
        target_duration_sec: float,
        speaker_ref: SpeakerRef | None,
        emotion: str | None,
        attempt: int,
    ) -> tuple[np.ndarray, int]:
        model = self._ensure_model()
        sr = int(getattr(model, "sample_rate", 24000))
        ref_wav = (
            self._load_ref_audio(speaker_ref.audio_path, sr)
            if speaker_ref is not None and Path(speaker_ref.audio_path).exists()
            else None
        )
        ref_text = (
            speaker_ref.reference_text
            if (self.clone_mode == "icl" and speaker_ref is not None and speaker_ref.reference_text)
            else None
        )

        # Qwen3-TTS 12Hz codec: 12 tokens/sec. Cap runaway hallucinations while giving margin.
        max_tokens = min(1200, max(96, int(target_duration_sec * 12 * 2.4)))
        temp = max(0.35, 0.75 - 0.15 * attempt)
        rep_pen = 1.10 + 0.15 * attempt

        gen = model.generate(
            text=text,
            lang_code=resolve_qwen3_language(target_lang),
            ref_audio=ref_wav,
            ref_text=ref_text,
            temperature=temp,
            repetition_penalty=rep_pen,
            max_tokens=max_tokens,
            split_pattern="",
            verbose=False,
        )
        return _concat_generation_chunks(gen)


class ChatterboxMLXDubber(_BaseMLXDubber):
    """Local Apple Silicon MLX Chatterbox-Turbo zero-shot expressive English voice cloner."""

    def __init__(
        self,
        *,
        provider_name: str = "chatterbox_mlx",
        model_id: str = DEFAULT_CHATTERBOX_MODEL,
        max_ref_sec: float = 12.0,
        max_retries: int = 2,
        synth_fn: Any | None = None,
    ) -> None:
        super().__init__(
            provider_name=provider_name,
            model_id=model_id,
            max_retries=max_retries,
            synth_fn=synth_fn,
        )
        self.max_ref_sec = max_ref_sec
        self._active_ref_key: str | None = None

    def _synthesize_once(
        self,
        text: str,
        *,
        target_lang: str,
        target_duration_sec: float,
        speaker_ref: SpeakerRef | None,
        emotion: str | None,
        attempt: int,
    ) -> tuple[np.ndarray, int]:
        model = self._ensure_model()
        sr = int(getattr(model, "sample_rate", 24000))
        ref_path = (
            speaker_ref.audio_path
            if speaker_ref is not None and Path(speaker_ref.audio_path).exists()
            else None
        )
        if ref_path is None:
            raise RuntimeError("ChatterboxMLXDubber requires a valid speaker reference WAV.")

        # Re-prepare conditionals only when speaker switches
        pass_ref: str | None = None
        if ref_path != self._active_ref_key:
            pass_ref = ref_path
            self._active_ref_key = ref_path

        # Chatterbox-Turbo 25Hz codec: 25 tokens/sec.
        max_tokens = min(800, max(120, int(target_duration_sec * 25 * 2.4)))
        temp = max(0.45, 0.75 - 0.15 * attempt)
        rep_pen = 1.20 + 0.15 * attempt

        gen = model.generate(
            text=text,
            ref_audio=pass_ref,
            temperature=temp,
            repetition_penalty=rep_pen,
            max_tokens=max_tokens,
            split_pattern=None,
            norm_loudness=True,
        )
        audio, out_sr = _concat_generation_chunks(gen)
        return audio, out_sr or sr


DUBBER_REGISTRY: ProviderRegistry[BaseDubber] = ProviderRegistry("dubber")
DUBBER_REGISTRY.register(
    "qwen3_mlx",
    lambda **kw: Qwen3MLXDubber(
        provider_name="qwen3_mlx",
        model_id=str(kw.pop("model_id", DEFAULT_QWEN3_TTS_MODEL)),
        clone_mode="x_vector",
        **kw,
    ),
)
DUBBER_REGISTRY.register(
    "qwen3_mlx_icl",
    lambda **kw: Qwen3MLXDubber(
        provider_name="qwen3_mlx_icl",
        model_id=str(kw.pop("model_id", DEFAULT_QWEN3_TTS_MODEL)),
        clone_mode="icl",
        **kw,
    ),
)
DUBBER_REGISTRY.register(
    "qwen3_mlx_0.6b",
    lambda **kw: Qwen3MLXDubber(
        provider_name="qwen3_mlx_0.6b",
        model_id=str(kw.pop("model_id", DEFAULT_QWEN3_TTS_SMALL_MODEL)),
        clone_mode="x_vector",
        **kw,
    ),
)
DUBBER_REGISTRY.register(
    "chatterbox_mlx",
    lambda **kw: ChatterboxMLXDubber(
        provider_name="chatterbox_mlx",
        model_id=str(kw.pop("model_id", DEFAULT_CHATTERBOX_MODEL)),
        **kw,
    ),
)


@dataclass(frozen=True)
class DubberMetadata:
    """User-facing metadata for presenting dubbing engines in Studio UI."""

    id: str
    label: str
    description: str
    recommended: bool = False
    ui_visible: bool = True
    requires_clean_vocals: bool = False
    sort_order: int = 100


DUBBER_METADATA: dict[str, DubberMetadata] = {
    "qwen3_mlx": DubberMetadata(
        id="qwen3_mlx",
        label="标准均衡 (Qwen3 · 推荐)",
        description=(
            "Qwen3-TTS 1.7B (x-vector) · 默认推荐："
            "英文发音自然、稳定抗底噪，适配绝大多数视频。"
        ),
        recommended=True,
        ui_visible=True,
        requires_clean_vocals=False,
        sort_order=10,
    ),
    "qwen3_mlx_icl": DubberMetadata(
        id="qwen3_mlx_icl",
        label="高相似克隆 (Qwen3 ICL)",
        description=(
            "Qwen3-TTS 1.7B (ICL) · 共用 1.7B 权重，声纹更贴近原声，"
            "但速度较慢、略带口音，且依赖纯净人声分离。"
        ),
        recommended=False,
        ui_visible=True,
        requires_clean_vocals=True,
        sort_order=20,
    ),
    "qwen3_mlx_0.6b": DubberMetadata(
        id="qwen3_mlx_0.6b",
        label="轻量快速 (Qwen3 0.6B)",
        description=(
            "Qwen3-TTS 0.6B (x-vector) · 显存占用更低、速度更快，"
            "但音质略弱且首次使用需额外下载权重。"
        ),
        recommended=False,
        ui_visible=False,
        requires_clean_vocals=False,
        sort_order=30,
    ),
    "chatterbox_mlx": DubberMetadata(
        id="chatterbox_mlx",
        label="Chatterbox Turbo（已淘汰）",
        description="已淘汰实验引擎：中→英跨语种音色相似度偏低且发音易抖动。",
        recommended=False,
        ui_visible=False,
        requires_clean_vocals=False,
        sort_order=90,
    ),
}


def list_ui_dubber_metadata(default_provider: str | None = None) -> list[DubberMetadata]:
    """Return curated dubber options for UI selectors while keeping CLI/registry intact."""
    items: list[DubberMetadata] = []
    for name in DUBBER_REGISTRY.list_names():
        meta = DUBBER_METADATA.get(name)
        if meta is None:
            meta = DubberMetadata(
                id=name,
                label=name,
                description="自定义注册配音引擎。",
                sort_order=50,
            )
        if meta.ui_visible or (default_provider and name == default_provider):
            items.append(meta)
    items.sort(
        key=lambda m: (
            0 if default_provider and m.id == default_provider else 1,
            m.sort_order,
            m.id,
        )
    )
    return items
