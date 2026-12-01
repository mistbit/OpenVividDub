"""L2 Full-Scale Multi-Scenario Chinese Benchmark Fetcher (~24+ hours, ~7GB disk budget).

Automatically fetches and indexes 6 authoritative open-access Chinese ground-truth sources:
  1. `ch_sims`         — 50 high-emotion Chinese movie/TV `.mp4` clips via HTTP-Range RemoteZip
  2. `m3ed`            — Full M3ED Chinese TV drama 7-emotion dialogue audio (~9.8h, ~24k utts)
  3. `fleurs_full`     — Full Google FLEURS `cmn_hans_cn <-> en_us` dev + test (~3.5h, ~1,350 utts)
  4. `seed_tts_full`   — Full ByteDance Seed-TTS-Eval Chinese benchmark (2,020 utts, ~2.5-3h)
  5. `alimeeting_eval` — Full AliMeeting Eval_Ali near + mono-far (~8h multi-speaker + exact RTTM)
  6. `vtlayout`        — TencentARC/VTLayout 4-class BOVText subtitle/title/scene/logo CSV
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import struct
import subprocess
import tarfile
import time
import wave
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import yaml

from open_vivid_dub.atoms.ingest import probe_media
from open_vivid_dub.bench.fetcher import _hf_endpoint, _run_ffmpeg
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas import (
    CaseSpec,
    CaseThresholds,
    Segment,
    TranscriptDoc,
)

ALIMEETING_EVAL_URL = (
    "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Eval_Ali.tar.gz"
)
VTLAYOUT_CSV_URL = (
    "https://raw.githubusercontent.com/TencentARC/VTLayout/main/BOV_Category_MM2023.csv"
)


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over an HTTP URL supporting `Accept-Ranges: bytes`."""

    def __init__(self, client: httpx.Client, url: str, *, buf_size: int = 256 * 1024) -> None:
        self._client = client
        self._url = url
        head = client.head(url)
        head.raise_for_status()
        cl = head.headers.get("content-length")
        if not cl:
            raise RuntimeError(f"Server did not provide Content-Length for {url}")
        self._size = int(cl)
        self._pos = 0
        self._buf_start = -1
        self._buf = b""
        self._buf_size = buf_size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            size = self._size - self._pos
        end = min(self._size, self._pos + size)
        need = end - self._pos
        if need <= 0:
            return b""

        # Serve from small read-ahead buffer when possible (makes ZipFile central-dir fast)
        if (
            self._buf_start >= 0
            and self._buf_start <= self._pos
            and end <= self._buf_start + len(self._buf)
        ):
            rel = self._pos - self._buf_start
            out = self._buf[rel : rel + need]
            self._pos += len(out)
            return out

        fetch_len = max(need, self._buf_size)
        fetch_end = min(self._size - 1, self._pos + fetch_len - 1)
        data = self._fetch_range(self._pos, fetch_end)
        self._buf_start = self._pos
        self._buf = data
        out = data[:need]
        self._pos += len(out)
        return out

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def _fetch_range(self, start: int, end: int) -> bytes:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._client.get(self._url, headers={"Range": f"bytes={start}-{end}"})
                resp.raise_for_status()
                return resp.content
            except Exception as exc:
                last_err = exc
                time.sleep(1.2 * (attempt + 1))
        raise RuntimeError(f"HTTP Range read failed [{start}-{end}]: {last_err}")


def _stream_download(url: str, dest: Path, *, timeout: float = 60.0) -> Path:
    """Resumable streaming download with `.part` temp file and retries."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    last_err: Exception | None = None
    for attempt in range(5):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "OpenVividDub/0.1"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code == 416:
                        # Already complete
                        part.replace(dest)
                        return dest
                    resp.raise_for_status()
                    mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
                    with part.open(mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=512 * 1024):
                            fh.write(chunk)
            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Streaming download failed for {url}: {last_err}")


def _wav_duration_sec(path: Path) -> float:
    """Fast WAV duration reader supporting both PCM (format 1) and IEEE float (format 3)."""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() / max(1, wf.getframerate())
    except Exception:
        pass
    # Fallback: parse RIFF/WAVE fmt + data chunks directly (handles IEEE float32 WAVs like FLEURS)
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return 0.0
            byte_rate = 0
            data_bytes = 0
            while True:
                ch_hdr = fh.read(8)
                if len(ch_hdr) < 8:
                    break
                cid, csize = struct.unpack("<4sI", ch_hdr)
                if cid == b"fmt ":
                    fmt_data = fh.read(csize)
                    if len(fmt_data) >= 12:
                        byte_rate = struct.unpack("<I", fmt_data[8:12])[0]
                elif cid == b"data":
                    data_bytes = csize
                    break
                else:
                    fh.seek(csize + (csize % 2), io.SEEK_CUR)
            return data_bytes / byte_rate if byte_rate > 0 else 0.0
    except Exception:
        return 0.0


def fetch_vtlayout_csv(datasets_dir: Path) -> Path:
    """Download TencentARC/VTLayout 4-class BOVText annotation CSV (~3.4 MB)."""
    out_dir = datasets_dir / "bovtext_vtlayout"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = _stream_download(VTLAYOUT_CSV_URL, out_dir / "BOV_Category_MM2023.csv")
    return csv_path


def fetch_ch_sims_remote_clips(
    benchmarks_root: Path,
    *,
    max_clips: int = 50,
) -> Path:
    """Extract `max_clips` high-emotion real Chinese movie MP4s from CH-SIMS Raw.zip via Range."""
    root = benchmarks_root.resolve()
    out_dir = root / "datasets" / "ch_sims_zh"
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    base = _hf_endpoint()

    label_csv = _stream_download(
        f"{base}/datasets/tamb2203579/CH-SIMS/resolve/main/label.csv",
        out_dir / "label.csv",
    )

    # CH-SIMS label.csv has no header: video_id,clip_id,text,m,t,a,v,label_str,split
    candidates: list[dict[str, object]] = []
    with label_csv.open("r", encoding="utf-8-sig") as fh:
        for row in csv.reader(fh):
            if len(row) < 9:
                continue
            vid, cid, text, score_s, _, _, _, emo_str, split = row[:9]
            try:
                score = float(score_s)
            except ValueError:
                continue
            if abs(score) < 0.8 or len(text.strip()) < 4:
                continue
            candidates.append(
                {
                    "video_id": vid.strip(),
                    "clip_id": cid.strip(),
                    "text": text.strip(),
                    "score": score,
                    "emotion_label": emo_str.strip(),
                    "split": split.strip(),
                }
            )

    # Prefer `test` split and balanced Positive/Negative across distinct movies
    candidates.sort(key=lambda r: (0 if r["split"] == "test" else 1, -abs(float(r["score"]))))
    selected: list[dict[str, object]] = []
    pos_cnt = neg_cnt = 0
    per_vid: Counter[str] = Counter()
    for rec in candidates:
        if len(selected) >= max_clips:
            break
        vid = str(rec["video_id"])
        if per_vid[vid] >= 3:
            continue
        is_pos = float(rec["score"]) > 0
        if is_pos and pos_cnt >= max_clips // 2:
            continue
        if (not is_pos) and neg_cnt >= max_clips // 2:
            continue
        selected.append(rec)
        per_vid[vid] += 1
        if is_pos:
            pos_cnt += 1
        else:
            neg_cnt += 1

    raw_zip_url = f"{base}/datasets/tamb2203579/CH-SIMS/resolve/main/Raw.zip"
    needed_map = {f"Raw/{r['video_id']}/{r['clip_id']}.mp4": r for r in selected}
    # Check which clips still need remote extraction
    missing_keys = [
        k
        for k, r in needed_map.items()
        if not (clips_dir / f"{r['video_id']}_{r['clip_id']}.mp4").exists()
    ]

    if missing_keys:
        with httpx.Client(follow_redirects=True, timeout=45.0) as client:
            remote_fh = _HTTPRangeFile(client, raw_zip_url, buf_size=512 * 1024)
            with zipfile.ZipFile(remote_fh) as zf:
                name_lookup = {info.filename.lstrip("./"): info.filename for info in zf.infolist()}
                for rel_key in missing_keys:
                    rec = needed_map[rel_key]
                    actual_name = name_lookup.get(rel_key)
                    if actual_name is None:
                        # Try without leading `Raw/`
                        alt = f"{rec['video_id']}/{rec['clip_id']}.mp4"
                        actual_name = name_lookup.get(alt)
                    if actual_name is None:
                        continue
                    dest = clips_dir / f"{rec['video_id']}_{rec['clip_id']}.mp4"
                    tmp = dest.with_suffix(".mp4.part")
                    tmp.write_bytes(zf.read(actual_name))
                    tmp.replace(dest)

    items: list[dict[str, object]] = []
    tot_dur = 0.0
    for rec in selected:
        clip_p = clips_dir / f"{rec['video_id']}_{rec['clip_id']}.mp4"
        if not clip_p.exists() or clip_p.stat().st_size == 0:
            continue
        info = probe_media(clip_p)
        tot_dur += info.duration_sec
        items.append(
            {
                "clip_key": f"{rec['video_id']}_{rec['clip_id']}",
                "video_path": str(clip_p),
                "duration_sec": round(info.duration_sec, 3),
                "zh_text": rec["text"],
                "emotion_label": rec["emotion_label"],
                "sentiment_score": rec["score"],
                "split": rec["split"],
            }
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "CH-SIMS (high-emotion real Chinese movie/TV clips)",
                "count": len(items),
                "total_duration_sec": round(tot_dur, 2),
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Assemble `tc04_drama_high_emotion` by concatenating 8 varied high-emotion clips (~35-45s)
    if items:
        tc04 = root / "cases" / "tc04_drama_high_emotion"
        gt = tc04 / "ground_truth"
        gt.mkdir(parents=True, exist_ok=True)
        chosen = items[:8]
        norm_dir = out_dir / "_tc04_norm"
        norm_dir.mkdir(parents=True, exist_ok=True)
        norm_files: list[Path] = []
        segs: list[Segment] = []
        cursor = 0.0
        for idx, it in enumerate(chosen, start=1):
            norm_mp4 = norm_dir / f"clip_{idx:02d}.mp4"
            _run_ffmpeg(
                [
                    "-i",
                    str(it["video_path"]),
                    "-vf",
                    "scale=720:1280:force_original_aspect_ratio=decrease,"
                    "pad=720:1280:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=24",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "192k",
                    str(norm_mp4),
                ],
                desc=f"normalize CH-SIMS clip {idx}",
            )
            cinfo = probe_media(norm_mp4)
            dur = max(0.3, cinfo.duration_sec)
            segs.append(
                Segment(
                    segment_id=f"seg_{idx:04d}",
                    start_sec=round(cursor, 3),
                    end_sec=round(cursor + dur, 3),
                    text=str(it["zh_text"]),
                    speaker_id=f"SPEAKER_{(idx - 1) % 2:02d}",
                    emotion=str(it["emotion_label"]),
                )
            )
            cursor += dur
            norm_files.append(norm_mp4)

        # Concat via filtergraph (re-encoding audio once avoids cumulative AAC priming drift!)
        inputs: list[str] = []
        filter_parts: list[str] = []
        for idx, nf in enumerate(norm_files):
            inputs.extend(["-i", str(nf)])
            filter_parts.append(f"[{idx}:v:0][{idx}:a:0]")
        filter_str = "".join(filter_parts) + f"concat=n={len(norm_files)}:v=1:a=1[v][a]"
        _run_ffmpeg(
            [
                *inputs,
                "-filter_complex",
                filter_str,
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "192k",
                str(tc04 / "input.mp4"),
            ],
            desc="concat tc04 CH-SIMS reel",
        )
        shutil.rmtree(norm_dir, ignore_errors=True)
        tdoc = TranscriptDoc(
            provider="ground_truth",
            source_audio_path=str(tc04 / "input.mp4"),
            language="zh",
            duration_sec=round(cursor, 3),
            segments=segs,
            elapsed_sec=0.0,
        )
        (gt / "transcript.json").write_text(tdoc.model_dump_json(indent=2), encoding="utf-8")

    return manifest_path


def fetch_m3ed_full(benchmarks_root: Path) -> Path:
    """Download & index full M3ED Chinese TV drama 7-emotion dialogue audio (~9.8h, ~1.2GB)."""
    root = benchmarks_root.resolve()
    out_dir = root / "datasets" / "m3ed_drama_emotion"
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    base = _hf_endpoint()

    ann_path = _stream_download(
        f"{base}/datasets/UnFaZeD07/M3ED/resolve/main/annotation.json",
        out_dir / "annotation.json",
    )

    manifest_path = out_dir / "manifest.json"
    existing_wavs = list(audio_dir.rglob("*.wav"))
    if len(existing_wavs) < 1000:
        tar_path = _stream_download(
            f"{base}/datasets/UnFaZeD07/M3ED/resolve/main/m3ed_raw_utts_audio.tar.gz",
            root / "raw" / "m3ed_raw_utts_audio.tar.gz",
            timeout=120.0,
        )
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(audio_dir, filter="data")
        tar_path.unlink(missing_ok=True)
        existing_wavs = list(audio_dir.rglob("*.wav"))

    wav_by_stem = {p.stem: p for p in existing_wavs}
    raw_ann = json.loads(ann_path.read_text(encoding="utf-8"))

    emo_counts: Counter[str] = Counter()
    items: list[dict[str, object]] = []
    tot_dur = 0.0
    for show_name, dialogs in raw_ann.items():
        if not isinstance(dialogs, dict):
            continue
        for dialog_id, ddata in dialogs.items():
            if not isinstance(ddata, dict):
                continue
            spk_info = ddata.get("SpeakerInfo", {})
            utts = ddata.get("Dialog", {})
            for utt_id, udata in utts.items():
                spk_key = str(udata.get("Speaker") or "A")
                wav_p = wav_by_stem.get(f"{spk_key}_{utt_id}") or wav_by_stem.get(utt_id)
                if wav_p is None:
                    continue
                dur = _wav_duration_sec(wav_p)
                tot_dur += dur
                emo_block = udata.get("EmoAnnotation", {}) or {}
                emo = str(emo_block.get("final_main_emo") or "Neutral")
                emo_counts[emo] += 1
                gender = str((spk_info.get(spk_key) or {}).get("Gender") or "unknown")
                items.append(
                    {
                        "utt_id": utt_id,
                        "show": show_name,
                        "dialog_id": dialog_id,
                        "speaker": f"{dialog_id}_{spk_key}",
                        "gender": gender,
                        "emotion": emo,
                        "zh_text": str(udata.get("Text") or "").strip(),
                        "wav_path": str(wav_p),
                        "duration_sec": round(dur, 3),
                    }
                )

    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "M3ED (Chinese TV Drama 7-Emotion Multi-Speaker Dialogues)",
                "count": len(items),
                "total_duration_sec": round(tot_dur, 1),
                "total_hours": round(tot_dur / 3600.0, 2),
                "emotion_distribution": dict(emo_counts.most_common()),
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def fetch_fleurs_full(benchmarks_root: Path) -> Path:
    """Download full Google FLEURS `cmn_hans_cn <-> en_us` dev + test splits (~3.5h)."""
    root = benchmarks_root.resolve()
    out_dir = root / "datasets" / "fleurs_zh_en_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = _hf_endpoint()

    items: list[dict[str, object]] = []
    tot_dur = 0.0

    for split in ("dev", "test"):
        split_dir = out_dir / split
        wav_dir = split_dir / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)

        zh_tsv = _stream_download(
            f"{base}/datasets/google/fleurs/resolve/main/data/cmn_hans_cn/{split}.tsv",
            split_dir / f"cmn_hans_cn_{split}.tsv",
        )
        en_tsv = _stream_download(
            f"{base}/datasets/google/fleurs/resolve/main/data/en_us/{split}.tsv",
            split_dir / f"en_us_{split}.tsv",
        )

        en_by_id: dict[str, str] = {}
        for line in en_tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                en_by_id.setdefault(parts[0], parts[2].strip())

        zh_rows: dict[str, tuple[str, str, str]] = {}
        for line in zh_tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 7 and parts[0] in en_by_id:
                zh_rows[parts[1].strip()] = (parts[0], parts[2].strip(), parts[6].strip())

        existing = list(wav_dir.glob("*.wav"))
        if len(existing) < int(len(zh_rows) * 0.9):
            tar_p = _stream_download(
                f"{base}/datasets/google/fleurs/resolve/main/data/cmn_hans_cn/audio/{split}.tar.gz",
                root / "raw" / f"fleurs_cmn_{split}.tar.gz",
                timeout=120.0,
            )
            with tarfile.open(tar_p, "r:gz") as tf:
                for member in tf:
                    if member.isfile() and member.name.endswith(".wav"):
                        fname = Path(member.name).name
                        dest = wav_dir / fname
                        if not dest.exists():
                            fobj = tf.extractfile(member)
                            if fobj is not None:
                                dest.write_bytes(fobj.read())
            tar_p.unlink(missing_ok=True)

        for wav_p in sorted(wav_dir.glob("*.wav")):
            meta = zh_rows.get(wav_p.name)
            if meta is None:
                continue
            sid, zh_txt, gender = meta
            dur = _wav_duration_sec(wav_p)
            tot_dur += dur
            items.append(
                {
                    "split": split,
                    "sentence_id": sid,
                    "wav_path": str(wav_p),
                    "zh_text": zh_txt,
                    "en_text": en_by_id[sid],
                    "gender": gender,
                    "duration_sec": round(dur, 3),
                }
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "Google FLEURS Full (cmn_hans_cn <-> en_us dev + test)",
                "count": len(items),
                "total_duration_sec": round(tot_dur, 1),
                "total_hours": round(tot_dur / 3600.0, 2),
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def fetch_seed_tts_full_pooled(benchmarks_root: Path, *, max_workers: int = 6) -> Path:
    """Download all 2,020 ByteDance Seed-TTS-Eval Chinese items with pooled HTTP connections."""
    root = benchmarks_root.resolve()
    out_dir = root / "datasets" / "seed_tts_eval_zh"
    prompts_dir = out_dir / "prompt-wavs"
    wavs_dir = out_dir / "wavs"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)
    base = _hf_endpoint()

    meta_path = _stream_download(
        f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/meta.lst",
        out_dir / "meta.lst",
    )
    lines = [ln.strip() for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    tasks: list[tuple[str, Path]] = []
    records: list[dict[str, object]] = []
    seen_dl: set[Path] = set()
    for ln in lines:
        parts = ln.split("|")
        if len(parts) < 4:
            continue
        utt_id, prompt_text, rel_prompt_wav, target_text = parts[:4]
        prompt_dest = prompts_dir / Path(rel_prompt_wav).name
        target_dest = wavs_dir / f"{utt_id}.wav"
        if prompt_dest not in seen_dl:
            seen_dl.add(prompt_dest)
            tasks.append(
                (
                    f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/{rel_prompt_wav}",
                    prompt_dest,
                )
            )
        if target_dest not in seen_dl:
            seen_dl.add(target_dest)
            tasks.append(
                (
                    f"{base}/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/wavs/{utt_id}.wav",
                    target_dest,
                )
            )
        records.append(
            {
                "utt_id": utt_id,
                "speaker_id": utt_id.split("-")[0],
                "prompt_text": prompt_text,
                "prompt_wav": str(prompt_dest),
                "target_text": target_text,
                "target_wav": str(target_dest),
            }
        )

    pending = [(u, p) for u, p in tasks if not (p.exists() and p.stat().st_size > 0)]
    if pending:
        limits = httpx.Limits(
            max_connections=max_workers * 2, max_keepalive_connections=max_workers
        )
        with httpx.Client(follow_redirects=True, timeout=30.0, limits=limits) as client:

            def _dl_one(url: str, dest: Path) -> bool:
                for attempt in range(4):
                    try:
                        r = client.get(url)
                        r.raise_for_status()
                        tmp = dest.with_suffix(".wav.part")
                        tmp.write_bytes(r.content)
                        tmp.replace(dest)
                        return True
                    except Exception:
                        time.sleep(1.2 * (attempt + 1))
                return False

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_dl_one, u, p) for u, p in pending]
                for fut in as_completed(futs):
                    fut.result()

    tot_dur = 0.0
    valid_records: list[dict[str, object]] = []
    for rec in records:
        tp = Path(str(rec["target_wav"]))
        pp = Path(str(rec["prompt_wav"]))
        if tp.exists() and pp.exists():
            dur = _wav_duration_sec(tp)
            tot_dur += dur
            rec["duration_sec"] = round(dur, 3)
            valid_records.append(rec)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "Seed-TTS-Eval Full Chinese (ByteDance Official Zero-Shot Cloning)",
                "count": len(valid_records),
                "unique_speakers": len({r["speaker_id"] for r in valid_records}),
                "total_duration_sec": round(tot_dur, 1),
                "total_hours": round(tot_dur / 3600.0, 2),
                "items": valid_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def _parse_praat_textgrid(tg_path: Path) -> list[Segment]:
    """Lightweight parser for AliMeeting Praat TextGrid speaker interval tiers."""
    text = tg_path.read_text(encoding="utf-8", errors="ignore")
    tier_blocks = re.split(r"item \[\d+\]:", text)[1:]
    segments: list[Segment] = []
    seg_idx = 0
    for block in tier_blocks:
        name_m = re.search(r'name\s*=\s*"([^"]+)"', block)
        spk = name_m.group(1).strip() if name_m else "SPEAKER_00"
        intervals = re.findall(
            r'xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*"([^"]*)"',
            block,
        )
        for xmin_s, xmax_s, utt in intervals:
            cleaned = utt.strip()
            if not cleaned or cleaned in {"sil", "<sil>", "NOSPEECH"}:
                continue
            s, e = float(xmin_s), float(xmax_s)
            if e > s + 0.05:
                seg_idx += 1
                segments.append(
                    Segment(
                        segment_id=f"seg_{seg_idx:04d}",
                        start_sec=round(s, 3),
                        end_sec=round(e, 3),
                        text=cleaned,
                        speaker_id=spk,
                        language="zh",
                    )
                )
    segments.sort(key=lambda x: (x.start_sec, x.end_sec))
    return segments


def fetch_alimeeting_eval(benchmarks_root: Path) -> Path:
    """Download AliMeeting Eval_Ali (~4h near + ~4h mono far = ~8h) from Shanghai OSS + RTTM."""
    root = benchmarks_root.resolve()
    out_dir = root / "datasets" / "alimeeting_eval"
    far_mono_dir = out_dir / "far_mono"
    near_dir = out_dir / "near"
    rttm_dir = out_dir / "rttm"
    transcript_dir = out_dir / "transcripts"
    for d in (far_mono_dir, near_dir, rttm_dir, transcript_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and len(list(far_mono_dir.glob("*.wav"))) >= 4:
        return manifest_path

    tar_path = _stream_download(
        ALIMEETING_EVAL_URL,
        root / "raw" / "Eval_Ali.tar.gz",
        timeout=180.0,
    )
    extract_tmp = root / "raw" / "_alimeeting_tmp"
    extract_tmp.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_tmp, filter="data")
    # Immediately remove 3.5GB tar.gz to preserve disk headroom!
    tar_path.unlink(missing_ok=True)

    # Downmix 8-channel far-field WAVs to channel-0 16k mono (saves ~87.5% disk)
    sessions: list[dict[str, object]] = []
    tot_far_dur = 0.0
    tot_near_dur = 0.0

    for far_wav in sorted(extract_tmp.rglob("Eval_Ali_far/audio_dir/*.wav")):
        sess_id = far_wav.stem
        mono_dst = far_mono_dir / f"{sess_id}.wav"
        subprocess.run(
            [
                resolve_ffmpeg(),
                "-y",
                "-v",
                "error",
                "-i",
                str(far_wav),
                "-af",
                "pan=mono|c0=c0",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                str(mono_dst),
            ],
            check=True,
        )
        dur = _wav_duration_sec(mono_dst)
        tot_far_dur += dur

        # Locate matching TextGrid using meeting prefix (e.g., R8001_M8004)
        meeting_prefix = "_".join(sess_id.split("_")[:2])
        tgs = list(extract_tmp.rglob(f"{meeting_prefix}*.TextGrid"))
        segs: list[Segment] = []
        for tg in tgs:
            segs.extend(_parse_praat_textgrid(tg))
        segs.sort(key=lambda x: (x.start_sec, x.end_sec))

        rttm_p = rttm_dir / f"{sess_id}.rttm"
        rttm_p.write_text(
            "\n".join(
                f"SPEAKER {sess_id} 1 {s.start_sec:.3f} {s.duration_sec:.3f} "
                f"<NA> <NA> {s.speaker_id} <NA> <NA>"
                for s in segs
            )
            + "\n",
            encoding="utf-8",
        )
        tr_p = transcript_dir / f"{sess_id}.json"
        tr_p.write_text(
            TranscriptDoc(
                provider="ground_truth",
                source_audio_path=str(mono_dst),
                language="zh",
                duration_sec=round(dur, 3),
                segments=segs,
                elapsed_sec=0.0,
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )
        sessions.append(
            {
                "session_id": sess_id,
                "far_mono_wav": str(mono_dst),
                "rttm_path": str(rttm_p),
                "transcript_path": str(tr_p),
                "duration_sec": round(dur, 2),
                "segment_count": len(segs),
                "speaker_count": len({s.speaker_id for s in segs}),
            }
        )

    # Keep clean individual headset near-field WAVs (mono 16k, very compact!)
    near_files: list[str] = []
    for nwav in sorted(extract_tmp.rglob("Eval_Ali_near/audio_dir/*.wav")):
        dst = near_dir / nwav.name
        shutil.move(str(nwav), str(dst))
        tot_near_dur += _wav_duration_sec(dst)
        near_files.append(str(dst))

    # Remove unpacked 8ch temporary directory
    shutil.rmtree(extract_tmp, ignore_errors=True)

    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "AliMeeting Eval_Ali (Real Multi-Speaker Mandarin Far+Near Conferences)",
                "count": len(sessions),
                "far_sessions": len(sessions),
                "near_recordings": len(near_files),
                "far_duration_sec": round(tot_far_dur, 1),
                "near_duration_sec": round(tot_near_dur, 1),
                "total_duration_sec": round(tot_far_dur + tot_near_dur, 1),
                "total_hours": round((tot_far_dur + tot_near_dur) / 3600.0, 2),
                "sessions": sessions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Also build one dedicated 2-minute real far-field conference case (`l2_s04_alimeeting_real`)
    if sessions:
        lead = sessions[0]
        cdir = root / "cases" / "l2_s04_alimeeting_real"
        gt = cdir / "ground_truth"
        gt.mkdir(parents=True, exist_ok=True)
        full_tr = TranscriptDoc.model_validate_json(
            Path(str(lead["transcript_path"])).read_text(encoding="utf-8")
        )
        clipped_segs = [s for s in full_tr.segments if s.end_sec <= 120.0]
        # Align audio clip end tightly to the last included GT segment so no
        # unannotated trailing utterance leaks into CER/DER evaluation.
        clip_dur = round(max((s.end_sec for s in clipped_segs), default=120.0) + 0.25, 2)
        clip_dur = min(120.0, clip_dur)
        _run_ffmpeg(
            [
                "-i",
                str(lead["far_mono_wav"]),
                "-t",
                f"{clip_dur:.2f}",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(cdir / "input.wav"),
            ],
            desc="clip AliMeeting real conference case aligned to GT window",
        )
        (gt / "transcript.json").write_text(
            TranscriptDoc(
                provider="ground_truth",
                source_audio_path=str(cdir / "input.wav"),
                language="zh",
                duration_sec=clip_dur,
                segments=clipped_segs,
                elapsed_sec=0.0,
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )
        (gt / "diarization.rttm").write_text(
            "\n".join(
                f"SPEAKER l2_s04_alimeeting_real 1 {s.start_sec:.3f} {s.duration_sec:.3f} "
                f"<NA> <NA> {s.speaker_id} <NA> <NA>"
                for s in clipped_segs
            )
            + "\n",
            encoding="utf-8",
        )
        spec = CaseSpec(
            id="l2_s04_alimeeting_real",
            title="[L2-S04/S07] Real Far-Field Multi-Speaker Mandarin Meeting (120s, AliMeeting)",
            category="drama",
            aspect_ratio="audio",
            tier="A_public",
            source_datasets=["AliMeeting Eval_Ali (OpenSLR 119)"],
            has_bgm=False,
            expected_speakers=max(1, len({s.speaker_id for s in clipped_segs})),
            thresholds=CaseThresholds(asr_cer_max=0.08, diarization_der_max=0.15),
        )
        (cdir / "case.yaml").write_text(
            yaml.safe_dump(spec.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    return manifest_path


L2_SOURCES = ("vtlayout", "ch_sims", "fleurs_full", "m3ed", "seed_tts_full", "alimeeting_eval")


def fetch_l2_sources(
    benchmarks_root: Path,
    *,
    sources: list[str] | None = None,
) -> dict[str, Path]:
    """Fetch selected L2 authoritative datasets (defaults to all 6)."""
    chosen = sources or list(L2_SOURCES)
    out: dict[str, Path] = {}
    root = benchmarks_root.resolve()
    ds_dir = root / "datasets"
    for src in chosen:
        if src == "vtlayout":
            out["vtlayout"] = fetch_vtlayout_csv(ds_dir)
        elif src == "ch_sims":
            out["ch_sims"] = fetch_ch_sims_remote_clips(root, max_clips=50)
        elif src == "fleurs_full":
            out["fleurs_full"] = fetch_fleurs_full(root)
        elif src == "m3ed":
            out["m3ed"] = fetch_m3ed_full(root)
        elif src == "seed_tts_full":
            out["seed_tts_full"] = fetch_seed_tts_full_pooled(root)
        elif src == "alimeeting_eval":
            out["alimeeting_eval"] = fetch_alimeeting_eval(root)
        else:
            raise ValueError(f"Unknown L2 source '{src}'. Valid: {', '.join(L2_SOURCES)}")
    return out
