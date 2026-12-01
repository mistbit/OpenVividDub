"""Pluggable vocal/BGM separation providers (Apple Silicon MLX native RoFormer & Demucs)."""

from __future__ import annotations

import gc
import logging
import re
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.providers.base import BaseSeparator, ProviderRegistry
from open_vivid_dub.schemas import SeparateResult

TARGET_SAMPLE_RATE = 48000

# Curated high-performing MLX separation checkpoints
DEFAULT_MODEL_FILES: dict[str, str] = {
    # Kimberley Jensen Mel-Band RoFormer (Vocals SDR 12.60 dB)
    "mel_band_roformer": "vocals_mel_band_roformer.ckpt",
    # Native pre-converted MLX safetensors (67 MB, ultra-fast download & load)
    "mel_band_roformer_mlx": "mel-roformer-zfturbo-vocals-v1-mlx",
    # Unwa Bleedless fine-tune (minimizes vocal bleed left in BGM)
    "mel_band_roformer_bleedless": "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
    # Viperx BS-RoFormer-1297 (Vocals SDR 12.98 dB, Instrumental SDR 16.45 dB)
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    # Unwa InstVoc Duality V2 (dual-stem vocals + instrumental, Inst SDR 16.08 dB)
    "mel_band_roformer_duality": "melband_roformer_instvox_duality_v2.ckpt",
    # Demucs v4 fine-tuned (4-stem, sums drums+bass+other -> bgm.wav)
    "htdemucs": "htdemucs_ft.yaml",
}


def _run_ffmpeg(args: list[str], *, desc: str) -> None:
    proc = subprocess.run(
        [resolve_ffmpeg(), "-y", "-v", "error", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({desc}): {proc.stderr.strip()[-600:]}")


def _standardize_wav(src: Path, dst: Path) -> Path:
    """Convert raw separator stem output to standard 48kHz stereo 16-bit PCM WAV."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-i",
            str(src),
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "2",
            str(dst),
        ],
        desc=f"standardize {src.name} -> {dst.name}",
    )
    return dst


def _sum_stems_to_wav(stems: list[Path], dst: Path) -> Path:
    """Mix multiple non-vocal stems (e.g. Demucs drums+bass+other) into one 48k stereo BGM WAV."""
    if len(stems) == 1:
        return _standardize_wav(stems[0], dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    args: list[str] = []
    for p in stems:
        args.extend(["-i", str(p)])
    args.extend(
        [
            "-filter_complex",
            f"amix=inputs={len(stems)}:duration=longest:normalize=0",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "2",
            str(dst),
        ]
    )
    _run_ffmpeg(args, desc="mix non-vocal stems into bgm.wav")
    return dst


_STEM_TAG_RE = re.compile(r"_\(([^)]+)\)")


def _classify_stem_files(output_files: list[Path]) -> tuple[Path, list[Path]]:
    """Split separator output files into `(vocals_file, non_vocal_files)`."""
    vocals_file: Path | None = None
    non_vocals: list[Path] = []
    for fp in output_files:
        low = fp.name.lower()
        # Priority 1: Parse explicit `_(<stem>)` tag emitted by audio-separator
        # (avoids false matches when the model name itself contains `vocals`,
        # e.g. `source_audio_48k_(other)_vocals_mel_band_roformer.wav`).
        match = _STEM_TAG_RE.search(low)
        if match:
            stem = match.group(1).strip()
            if stem in {"vocals", "vocal", "lead vocals", "voice"}:
                vocals_file = fp
            else:
                non_vocals.append(fp)
            continue

        # Priority 2: Fallback filename matching for custom/non-standard separators
        if any(tag in low for tag in ("no_vocals", "no vocals", "instrumental", "accompaniment")):
            non_vocals.append(fp)
        elif low.startswith("vocals") or "vocal" in low:
            vocals_file = fp
        else:
            non_vocals.append(fp)

    if vocals_file is None or not non_vocals:
        names = [p.name for p in output_files]
        raise RuntimeError(
            f"Could not classify vocals and BGM stems from separator outputs: {names}"
        )
    return vocals_file, non_vocals


class MLXAudioSeparatorProvider(BaseSeparator):
    """Apple Silicon MLX-native separator powered by `mlx-audio-separator`."""

    def __init__(
        self,
        *,
        provider_name: str = "bs_roformer",
        model_filename: str | None = None,
        model_cache_dir: Path | None = None,
        normalization_threshold: float = 0.9,
        save_converted_safetensors: bool = True,
        mdxc_overlap: int = 8,
    ) -> None:
        self.name = provider_name
        self.model_filename = model_filename or DEFAULT_MODEL_FILES.get(
            provider_name, DEFAULT_MODEL_FILES["bs_roformer"]
        )
        self.model_cache_dir = model_cache_dir
        self.normalization_threshold = normalization_threshold
        self.save_converted_safetensors = save_converted_safetensors
        self.mdxc_overlap = mdxc_overlap
        self._separator: object | None = None

    def _ensure_loaded(self, tmp_out_dir: Path) -> object:
        try:
            from mlx_audio_separator.core import Separator  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "mlx-audio-separator is not installed. Run `uv sync --extra separate`."
            ) from exc

        if self._separator is None:
            kwargs: dict[str, object] = {
                "log_level": logging.WARNING,
                "output_dir": str(tmp_out_dir),
                "output_format": "WAV",
                "normalization_threshold": self.normalization_threshold,
                "save_converted_safetensors": self.save_converted_safetensors,
                "mdxc_params": {
                    "segment_size": 256,
                    "override_model_segment_size": False,
                    "batch_size": 1,
                    "overlap": self.mdxc_overlap,
                    "pitch_shift": 0,
                },
            }
            if self.model_cache_dir is not None:
                kwargs["model_file_dir"] = str(self.model_cache_dir)
            sep = Separator(**kwargs)
            last_err: Exception | None = None
            for attempt in range(1, 4):
                try:
                    sep.load_model(model_filename=self.model_filename)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < 3 and any(
                        tok in type(exc).__name__.lower() or tok in str(exc).lower()
                        for tok in ("ssl", "connection", "timeout", "chunked", "eof", "reset")
                    ):
                        time.sleep(2.0 * attempt)
                        continue
                    raise
            if last_err is not None:
                raise last_err
            self._separator = sep
        else:
            # Reuse loaded weights across files, updating BOTH outer and model_instance output_dir
            self._separator.output_dir = str(tmp_out_dir)  # type: ignore[attr-defined]
            model_inst = getattr(self._separator, "model_instance", None)
            if model_inst is not None:
                model_inst.output_dir = str(tmp_out_dir)
        return self._separator

    def unload(self) -> None:
        """Explicitly drop weights and reclaim Apple Silicon unified GPU memory."""
        self._separator = None
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-untyped]

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def separate(self, input_audio: Path, output_dir: Path) -> SeparateResult:
        t0 = time.perf_counter()
        in_path = input_audio.resolve()
        if not in_path.exists():
            raise FileNotFoundError(f"Input audio not found: {in_path}")

        out_dir = output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        tmp_raw_dir = Path(tempfile.mkdtemp(prefix="ovd_sep_", dir=str(out_dir)))
        try:
            sep = self._ensure_loaded(tmp_raw_dir)
            raw_outputs = sep.separate(str(in_path))  # type: ignore[attr-defined]
            failed_files = getattr(sep, "failed_files", None)
            if failed_files:
                raise RuntimeError(f"Separator reported failed files: {failed_files}")
            resolved_files: list[Path] = []
            for item in raw_outputs:
                p = Path(item)
                if not p.is_absolute():
                    p = tmp_raw_dir / p
                if p.exists():
                    resolved_files.append(p)

            vocals_raw, bgm_raws = _classify_stem_files(resolved_files)
            vocals_out = _standardize_wav(vocals_raw, out_dir / "vocals.wav")
            bgm_out = _sum_stems_to_wav(bgm_raws, out_dir / "bgm.wav")
        finally:
            shutil.rmtree(tmp_raw_dir, ignore_errors=True)

        with wave.open(str(vocals_out), "rb") as wf:
            duration_sec = wf.getnframes() / float(wf.getframerate() or TARGET_SAMPLE_RATE)
        elapsed = round(time.perf_counter() - t0, 3)
        result = SeparateResult(
            provider=f"{self.name}:{self.model_filename}",
            input_audio_path=str(in_path),
            vocals_path=str(vocals_out),
            bgm_path=str(bgm_out),
            sample_rate=TARGET_SAMPLE_RATE,
            duration_sec=round(duration_sec, 4),
            elapsed_sec=elapsed,
        )
        (out_dir / "separate_result.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )
        return result


SEPARATOR_REGISTRY: ProviderRegistry[BaseSeparator] = ProviderRegistry("separator")
for _name, _ckpt in DEFAULT_MODEL_FILES.items():
    SEPARATOR_REGISTRY.register(
        _name,
        lambda _n=_name, _c=_ckpt, **kw: MLXAudioSeparatorProvider(
            provider_name=_n,
            model_filename=kw.pop("model_filename", _c),
            **kw,
        ),
    )
