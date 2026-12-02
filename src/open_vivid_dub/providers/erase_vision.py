"""macOS Apple Vision (ANE / Metal GPU) OCR helper & Atom 07 model cache resolver."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

_VISION_SWIFT_SOURCE = r"""import Foundation
import Vision
import AppKit

func processLine(_ line: String) {
    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return }
    let parts = trimmed.split(separator: "\t", maxSplits: 1).map(String.init)
    let path = parts[0]
    let levelStr = parts.count > 1 ? parts[1] : "accurate"

    guard let image = NSImage(contentsOfFile: path),
          let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        print("[]")
        fflush(stdout)
        return
    }
    let w = Double(cgImage.width)
    let h = Double(cgImage.height)

    var results: [[String: Any]] = []
    let request = VNRecognizeTextRequest { req, _ in
        guard let obs = req.results as? [VNRecognizedTextObservation] else { return }
        for o in obs {
            guard let top = o.topCandidates(1).first else { continue }
            let box = o.boundingBox
            let x1 = max(0, Int(round(box.origin.x * w)))
            let x2 = min(Int(w), Int(round((box.origin.x + box.size.width) * w)))
            let y1 = max(0, Int(round((1.0 - box.origin.y - box.size.height) * h)))
            let y2 = min(Int(h), Int(round((1.0 - box.origin.y) * h)))
            if x2 > x1 && y2 > y1 {
                results.append([
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "text": top.string,
                    "conf": Double(top.confidence)
                ])
            }
        }
    }
    request.recognitionLevel = (levelStr == "fast") ? .fast : .accurate
    request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US"]
    request.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try? handler.perform([request])

    if let data = try? JSONSerialization.data(withJSONObject: results),
       let jsonStr = String(data: data, encoding: .utf8) {
        print(jsonStr)
    } else {
        print("[]")
    }
    fflush(stdout)
}

while let line = readLine() {
    processLine(line)
}
"""


def resolve_erase_cache_dir() -> Path:
    """Resolve persistent cache directory for Atom 07 binaries and neural weights.

    Respects `OVD_ERASE_CACHE_DIR` -> `TORCH_HOME/open_vivid_dub/erase` ->
    `~/.cache/open_vivid_dub/erase` so external-drive cache isolation works seamlessly.
    """
    env_dir = os.environ.get("OVD_ERASE_CACHE_DIR")
    if env_dir:
        base = Path(env_dir).expanduser().resolve()
    elif os.environ.get("TORCH_HOME"):
        base = Path(os.environ["TORCH_HOME"]).expanduser().resolve() / "open_vivid_dub" / "erase"
    else:
        base = Path.home() / ".cache" / "open_vivid_dub" / "erase"
    base.mkdir(parents=True, exist_ok=True)
    return base


def is_apple_vision_available() -> bool:
    """Return True when running on macOS with `swiftc` (or a prebuilt Vision helper) available."""
    if platform.system() != "Darwin":
        return False
    if shutil.which("swiftc") is not None:
        return True
    digest = hashlib.sha256(_VISION_SWIFT_SOURCE.encode("utf-8")).hexdigest()[:10]
    bin_path = resolve_erase_cache_dir() / "bin" / f"ovd_vision_ocr_{digest}"
    return bin_path.exists() and os.access(bin_path, os.X_OK)


def ensure_vision_ocr_binary() -> Path:
    """Compile (once) and return the native macOS Apple Vision OCR helper binary."""
    if platform.system() != "Darwin":
        raise RuntimeError("Apple Vision OCR is only supported on macOS.")
    digest = hashlib.sha256(_VISION_SWIFT_SOURCE.encode("utf-8")).hexdigest()[:10]
    bin_dir = resolve_erase_cache_dir() / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    bin_path = bin_dir / f"ovd_vision_ocr_{digest}"
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path

    swiftc = shutil.which("swiftc")
    if swiftc is None:
        raise RuntimeError(
            "Apple Vision OCR requires Xcode Command Line Tools (`swiftc`). "
            "Install via `xcode-select --install` or use `--provider rapidocr`."
        )

    src_path = bin_dir / f"ovd_vision_ocr_{digest}.swift"
    tmp_bin = bin_dir / f".ovd_vision_ocr_{digest}.{os.getpid()}"
    src_path.write_text(_VISION_SWIFT_SOURCE, encoding="utf-8")
    proc = subprocess.run(
        [swiftc, "-O", str(src_path), "-o", str(tmp_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile Apple Vision OCR helper: {proc.stderr[:400]}")
    tmp_bin.replace(bin_path)
    return bin_path


class AppleVisionOCRClient:
    """Persistent stdin/stdout client to macOS Apple Vision (`VNRecognizeTextRequest`)."""

    def __init__(self, *, recognition_level: str = "accurate") -> None:
        self.recognition_level = recognition_level
        self._bin_path = ensure_vision_ocr_binary()
        self._tmp = tempfile.TemporaryDirectory(prefix="ovd_vision_")
        self._frame_path = Path(self._tmp.name) / "frame.jpg"
        self._proc = subprocess.Popen(
            [str(self._bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def recognize(
        self, img_bgr: np.ndarray, *, level: str | None = None
    ) -> list[tuple[list[list[float]], str, float]]:
        """Run Vision OCR on one BGR frame/crop and return RapidOCR-compatible boxes."""
        if self._proc.poll() is not None:
            raise RuntimeError("Apple Vision OCR helper exited unexpectedly.")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        cv2.imwrite(str(self._frame_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rec_level = level or self.recognition_level
        self._proc.stdin.write(f"{self._frame_path}\t{rec_level}\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            return []
        try:
            items = json.loads(line)
        except json.JSONDecodeError:
            return []
        out: list[tuple[list[list[float]], str, float]] = []
        for it in items:
            x1, y1, x2, y2 = int(it["x1"]), int(it["y1"]), int(it["x2"]), int(it["y2"])
            poly: list[list[float]] = [
                [float(x1), float(y1)],
                [float(x2), float(y1)],
                [float(x2), float(y2)],
                [float(x1), float(y2)],
            ]
            out.append((poly, str(it["text"]), float(it["conf"])))
        return out

    def close(self) -> None:
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
        self._tmp.cleanup()

    def __enter__(self) -> AppleVisionOCRClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
