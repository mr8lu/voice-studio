from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import soundfile as sf

from .audio_utils import convert_to_wav, inspect_audio

logger = logging.getLogger(__name__)

SWIFT_SOURCE_PATH = Path(__file__).resolve().parent / "native" / "apple_transcribe.swift"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "voice-monologue" / "bin"

_BUILD_LOCK = threading.Lock()
_CACHED_BINARY: Path | None = None
_STATUS_CACHE: dict[str, Any] | None = None


def _source_digest() -> str:
    data = SWIFT_SOURCE_PATH.read_bytes()
    return hashlib.sha256(data).hexdigest()[:12]


def _ensure_helper_binary(*, cache_dir: Path | None = None) -> Path:
    """Compile and cache the native macOS Apple SpeechAnalyzer CLI helper on demand."""
    global _CACHED_BINARY

    if platform.system() != "Darwin":
        raise RuntimeError("Native Apple Speech-to-Text is only available on macOS.")
    if not SWIFT_SOURCE_PATH.exists():
        raise FileNotFoundError(f"Native Swift transcription source not found: {SWIFT_SOURCE_PATH}")

    target_dir = cache_dir or DEFAULT_CACHE_DIR
    digest = _source_digest()
    binary_path = target_dir / f"apple_transcribe_{digest}"

    with _BUILD_LOCK:
        if _CACHED_BINARY is not None and _CACHED_BINARY == binary_path and binary_path.exists():
            return binary_path
        if binary_path.exists() and os.access(binary_path, os.X_OK):
            _CACHED_BINARY = binary_path
            return binary_path

        swiftc = shutil.which("swiftc")
        if not swiftc:
            raise RuntimeError(
                "Swift compiler (swiftc) not found. Install Xcode Command Line Tools (`xcode-select --install`) "
                "to enable native macOS Speech-to-Text."
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_bin = target_dir / f"apple_transcribe_{digest}.tmp.{os.getpid()}"
        try:
            proc = subprocess.run(
                [swiftc, "-O", "-parse-as-library", str(SWIFT_SOURCE_PATH), "-o", str(tmp_bin)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"Failed to compile Apple Speech helper: {err[:400]}")
            os.chmod(tmp_bin, 0o755)
            os.replace(tmp_bin, binary_path)
            _CACHED_BINARY = binary_path
            return binary_path
        finally:
            if tmp_bin.exists():
                tmp_bin.unlink(missing_ok=True)


def get_speech_status(locale: str = "en-US", *, refresh: bool = False) -> dict[str, Any]:
    """Return availability status of native Apple Speech-to-Text."""
    global _STATUS_CACHE
    if _STATUS_CACHE is not None and not refresh:
        return dict(_STATUS_CACHE)

    if platform.system() != "Darwin":
        res = {
            "available": False,
            "engine": "apple_speech_analyzer",
            "locale": locale,
            "status": "unsupported_os",
            "detail": "Requires macOS 26+ with Apple Speech framework.",
        }
        _STATUS_CACHE = res
        return dict(res)

    try:
        binary = _ensure_helper_binary()
        proc = subprocess.run(
            [str(binary), "--check", locale],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            res = {
                "available": False,
                "engine": "apple_speech_analyzer",
                "locale": locale,
                "status": "unavailable",
                "detail": err or "Apple SpeechAnalyzer is unavailable on this Mac.",
            }
            _STATUS_CACHE = res
            return dict(res)

        parsed = json.loads(proc.stdout.strip())
        res = {
            "available": bool(parsed.get("available", False)),
            "engine": str(parsed.get("engine", "apple_speech_analyzer")),
            "locale": str(parsed.get("locale", locale)),
            "status": str(parsed.get("status", "installed")),
            "detail": "Native macOS on-device SpeechAnalyzer ready.",
        }
        _STATUS_CACHE = res
        return dict(res)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("Native Apple Speech check failed: %s", exc)
        res = {
            "available": False,
            "engine": "apple_speech_analyzer",
            "locale": locale,
            "status": "error",
            "detail": str(exc),
        }
        _STATUS_CACHE = res
        return dict(res)


def recommend_reference_crop(
    segments: list[dict[str, Any]],
    duration_sec: float,
    *,
    target_min: float = 7.5,
    target_max: float = 11.5,
    hard_max: float = 12.0,
) -> dict[str, Any] | None:
    """Choose the cleanest complete-sentence 8-12s window from word-timed segments.

    Returns None when the audio is already <= hard_max seconds.
    """
    if duration_sec <= hard_max:
        return None

    clean_segs = [
        s
        for s in segments
        if str(s.get("text", "")).strip()
        and float(s.get("end_sec", 0.0)) > float(s.get("start_sec", 0.0))
    ]
    if not clean_segs:
        end = round(min(10.5, duration_sec), 3)
        return {
            "start_sec": 0.0,
            "end_sec": end,
            "duration_sec": end,
            "text": "",
        }

    sentence_end_chars = (".", "!", "?")
    ideal_len = 10.0

    # Candidate start indices: index 0, plus any word right after sentence-ending punctuation
    # or a clear silence pause (>= 0.35s).
    start_indices: list[tuple[int, float]] = [(0, 1.5)]
    for idx in range(1, len(clean_segs)):
        prev = clean_segs[idx - 1]
        cur = clean_segs[idx]
        prev_text = str(prev["text"]).strip()
        gap = float(cur["start_sec"]) - float(prev["end_sec"])
        if prev_text.endswith(sentence_end_chars):
            start_indices.append((idx, 1.2))
        elif gap >= 0.35:
            start_indices.append((idx, 0.4))

    best_score = -1e9
    best_candidate: tuple[int, int] | None = None

    for s_idx, start_bonus in start_indices:
        w_start = float(clean_segs[s_idx]["start_sec"])
        for e_idx in range(s_idx, len(clean_segs)):
            w_end = float(clean_segs[e_idx]["end_sec"])
            span = w_end - w_start
            if span > hard_max - 0.15:
                break
            if span < 3.0:
                continue

            end_text = str(clean_segs[e_idx]["text"]).strip()
            ends_sentence = end_text.endswith(sentence_end_chars)
            ends_clause = end_text.endswith((",", ";", ":"))
            next_gap = (
                float(clean_segs[e_idx + 1]["start_sec"]) - w_end
                if e_idx + 1 < len(clean_segs)
                else 0.5
            )

            score = start_bonus
            if ends_sentence:
                score += 4.0
            elif ends_clause or next_gap >= 0.3:
                score += 1.5

            if target_min <= span <= target_max:
                score += 3.0 - abs(span - ideal_len) * 0.35
            elif span < target_min:
                score -= (target_min - span) * 1.2
            else:
                score -= (span - target_max) * 2.0

            # Slight preference for earlier segments (usually freshest vocal energy)
            score -= w_start * 0.015

            if score > best_score:
                best_score = score
                best_candidate = (s_idx, e_idx)

    if best_candidate is None:
        # Fallback: take words from start up to hard_max
        s_idx = 0
        e_idx = 0
        w_start = float(clean_segs[0]["start_sec"])
        for idx, seg in enumerate(clean_segs):
            if float(seg["end_sec"]) - w_start <= hard_max - 0.15:
                e_idx = idx
            else:
                break
        best_candidate = (s_idx, e_idx)

    s_idx, e_idx = best_candidate
    pad_before = 0.08
    pad_after = 0.12

    prev_end = float(clean_segs[s_idx - 1]["end_sec"]) if s_idx > 0 else 0.0
    next_start = float(clean_segs[e_idx + 1]["start_sec"]) if e_idx + 1 < len(clean_segs) else duration_sec

    raw_start = float(clean_segs[s_idx]["start_sec"])
    raw_end = float(clean_segs[e_idx]["end_sec"])

    start_sec = max(0.0, raw_start - min(pad_before, max(0.0, (raw_start - prev_end) * 0.45)))
    end_sec = min(duration_sec, raw_end + min(pad_after, max(0.0, (next_start - raw_end) * 0.45)))

    if end_sec - start_sec > hard_max:
        end_sec = min(duration_sec, start_sec + hard_max)

    cropped_text = " ".join(str(seg["text"]).strip() for seg in clean_segs[s_idx : e_idx + 1]).strip()
    start_sec = round(start_sec, 3)
    end_sec = round(end_sec, 3)
    return {
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": round(max(0.0, end_sec - start_sec), 3),
        "text": cropped_text,
    }


def transcribe_audio_native(
    audio_path: str | Path,
    *,
    locale: str = "en-US",
    start_sec: float | None = None,
    end_sec: float | None = None,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    """Transcribe an audio file using macOS native on-device Apple SpeechAnalyzer.

    Returns a dictionary containing:
      - text: full punctuated transcript
      - locale: resolved Apple Speech locale
      - engine: 'apple_speech_analyzer'
      - duration_sec: duration of transcribed audio
      - segments: word-level timestamp segments [{text, start_sec, end_sec}]
      - recommended_crop: optimal 8-12s complete-sentence crop window if duration > 12s, else None
    """
    src = Path(audio_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    binary = _ensure_helper_binary()

    with tempfile.TemporaryDirectory(prefix="voice_studio_stt_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "input.wav"
        duration, _sr, _ch = convert_to_wav(src, tmp_wav, target_sr=24000)

        target_file = tmp_wav
        effective_duration = duration

        if start_sec is not None or end_sec is not None:
            s = max(0.0, float(start_sec or 0.0))
            e = min(duration, float(end_sec if end_sec is not None else duration))
            if e <= s + 0.05:
                raise ValueError(f"Invalid transcription crop window: {s:.2f}s - {e:.2f}s.")
            data, read_sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            s_idx = round(s * read_sr)
            e_idx = min(len(data), round(e * read_sr))
            sliced = data[s_idx:e_idx]
            if len(sliced) == 0:
                raise ValueError("Selected audio region is empty.")
            sliced_wav = Path(tmp_dir) / "slice.wav"
            sf.write(str(sliced_wav), sliced, read_sr, subtype="PCM_16")
            target_file = sliced_wav
            effective_duration, _, _ = inspect_audio(sliced_wav)

        proc = subprocess.run(
            [str(binary), str(target_file), locale],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"Apple Speech transcription failed: {err or 'unknown error'}")

        try:
            payload = json.loads(proc.stdout.strip())
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Unexpected output from Apple Speech helper: {proc.stdout[:200]}") from exc

        text = str(payload.get("text", "")).strip()
        segments = payload.get("segments") or []
        reported_dur = float(payload.get("duration_sec") or effective_duration)
        recommended_crop = (
            recommend_reference_crop(segments, reported_dur)
            if start_sec is None and end_sec is None
            else None
        )

        return {
            "text": text,
            "locale": str(payload.get("locale", locale)),
            "engine": str(payload.get("engine", "apple_speech_analyzer")),
            "duration_sec": round(reported_dur, 3),
            "segments": segments,
            "recommended_crop": recommended_crop,
        }
