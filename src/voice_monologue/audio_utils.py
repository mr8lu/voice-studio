from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SUPPORTED_UPLOAD_EXTENSIONS = {
    ".wav",
    ".flac",
    ".ogg",
    ".aif",
    ".aiff",
    ".m4a",
    ".mp3",
    ".aac",
    ".caf",
    ".webm",
}


def inspect_audio(path: str | Path) -> tuple[float, int, int]:
    """Return (duration_seconds, sample_rate, channels) for a soundfile-readable audio file."""
    info = sf.info(str(path))
    duration = info.frames / info.samplerate if info.samplerate > 0 else 0.0
    return round(float(duration), 3), int(info.samplerate), int(info.channels)


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Lightweight linear resampling using NumPy (avoids loading heavy torch/torchaudio)."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    ratio = target_sr / orig_sr
    new_len = max(1, round(len(audio) * ratio))
    old_idx = np.linspace(0.0, len(audio) - 1, num=len(audio), dtype=np.float64)
    new_idx = np.linspace(0.0, len(audio) - 1, num=new_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, audio).astype(np.float32)


def convert_to_wav(src_path: str | Path, dst_path: str | Path) -> tuple[float, int, int]:
    """Convert an audio file into a clean mono 16-bit PCM WAV file.

    Uses soundfile directly when possible, falling back to macOS afconvert or ffmpeg
    for compressed formats like .m4a or .mp3 without loading heavy ML libraries.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        data, sr = sf.read(str(src), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        sf.write(str(dst), data, sr, subtype="PCM_16")
        return inspect_audio(dst)
    except Exception as first_err:
        afconvert = shutil.which("afconvert")
        ffmpeg = shutil.which("ffmpeg")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = Path(tmp_dir) / "converted.wav"
            converted = False

            if afconvert:
                proc = subprocess.run(
                    [afconvert, "-f", "WAVE", "-d", "LEI16", str(src), str(tmp_wav)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0 and tmp_wav.exists():
                    converted = True

            if not converted and ffmpeg:
                proc = subprocess.run(
                    [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-c:a", "pcm_s16le", str(tmp_wav)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0 and tmp_wav.exists():
                    converted = True

            if not converted:
                raise ValueError(
                    f"Unsupported audio format '{src.suffix or 'unknown'}'. "
                    "Please upload WAV, FLAC, OGG, or record directly in the browser."
                ) from first_err

            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1, dtype=np.float32)
            sf.write(str(dst), data, sr, subtype="PCM_16")
            return inspect_audio(dst)


def compute_waveform_peaks(path: str | Path, num_bins: int = 240) -> dict[str, object]:
    """Compute a normalized peak amplitude envelope for fast UI waveform rendering."""
    num_bins = max(16, min(num_bins, 1000))
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)

    total_samples = len(data)
    duration = total_samples / sr if sr > 0 else 0.0

    if total_samples == 0:
        return {
            "peaks": [0.0] * num_bins,
            "duration_sec": 0.0,
            "sample_rate": int(sr),
        }

    abs_data = np.abs(data)
    max_val = float(np.max(abs_data))
    if max_val > 0:
        abs_data = abs_data / max_val

    edges = np.linspace(0, total_samples, num=num_bins + 1, dtype=int)
    peaks: list[float] = []
    for idx in range(num_bins):
        start, end = int(edges[idx]), int(edges[idx + 1])
        if end <= start:
            end = min(start + 1, total_samples)
        chunk_max = float(np.max(abs_data[start:end])) if start < total_samples else 0.0
        peaks.append(round(chunk_max, 4))

    return {
        "peaks": peaks,
        "duration_sec": round(float(duration), 3),
        "sample_rate": int(sr),
    }


def stitch_wav_files(
    wav_paths: list[str | Path],
    output_path: str | Path,
    *,
    pause_seconds: float = 0.45,
) -> tuple[float, int]:
    """Stitch WAV files sequentially with configurable silence pauses, using NumPy only."""
    if not wav_paths:
        raise ValueError("No audio files provided to stitch.")

    segments: list[np.ndarray] = []
    target_sr: int | None = None

    for raw_path in wav_paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio segment not found: {path}")
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        if target_sr is None:
            target_sr = int(sr)
        elif int(sr) != target_sr:
            data = _resample_linear(data, int(sr), target_sr)
        segments.append(data)

    assert target_sr is not None
    pause_samples = max(0, round(max(0.0, pause_seconds) * target_sr))
    pause = np.zeros(pause_samples, dtype=np.float32)

    stitched: list[np.ndarray] = []
    for idx, seg in enumerate(segments):
        if idx > 0 and pause_samples > 0:
            stitched.append(pause)
        stitched.append(seg)

    full_wav = np.concatenate(stitched)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), full_wav, target_sr, subtype="PCM_16")
    duration = len(full_wav) / target_sr if target_sr > 0 else 0.0
    return round(float(duration), 3), target_sr
