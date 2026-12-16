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


def convert_to_wav(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    target_sr: int | None = 24000,
) -> tuple[float, int, int]:
    """Convert an audio file (including iOS Voice Memo .m4a/.caf/.aac) into clean mono 16-bit PCM WAV.

    Uses soundfile directly when possible, falling back to macOS afconvert or ffmpeg
    for compressed formats like .m4a or .mp3 without loading heavy ML libraries.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _finalize(data: np.ndarray, sr: int) -> tuple[float, int, int]:
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        out_sr = int(sr)
        if target_sr is not None and out_sr != target_sr and len(data) > 0:
            data = _resample_linear(data, out_sr, target_sr)
            out_sr = target_sr
        sf.write(str(dst), data, out_sr, subtype="PCM_16")
        return inspect_audio(dst)

    try:
        data, sr = sf.read(str(src), dtype="float32", always_2d=False)
        return _finalize(data, int(sr))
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
                    "Please upload WAV, M4A (iOS Voice Memo), FLAC, OGG, or record directly in the browser."
                ) from first_err

            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
            return _finalize(data, int(sr))


def _highpass_fft(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Zero-phase FFT high-pass filter with smooth roll-off (removes rumble/AC hum without phase distortion)."""
    n = len(audio)
    if n < 32 or cutoff_hz <= 0:
        return audio
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(audio.astype(np.float64))
    # Smooth 4th-order Butterworth-like magnitude response
    ratio = freqs / max(cutoff_hz, 1.0)
    gain = (ratio**4) / (1.0 + ratio**4)
    filtered = np.fft.irfft(spec * gain, n=n)
    return filtered.astype(np.float32)


def _spectral_denoise(audio: np.ndarray, sr: int, strength: float) -> np.ndarray:
    """Gentle STFT spectral-subtraction noise reduction tuned for speech recordings."""
    if strength <= 0.0 or len(audio) < 1024:
        return audio

    strength = float(np.clip(strength, 0.0, 1.0))
    win_len = 512 if sr <= 24000 else 1024
    hop = win_len // 4
    window = np.hanning(win_len).astype(np.float32)

    pad_len = (hop - (len(audio) - win_len) % hop) % hop
    padded = np.pad(audio, (win_len // 2, pad_len + win_len // 2), mode="reflect")
    num_frames = 1 + (len(padded) - win_len) // hop
    if num_frames < 4:
        return audio

    frames = np.lib.stride_tricks.sliding_window_view(padded, win_len)[::hop][:num_frames]
    windowed = frames * window[None, :]
    spec = np.fft.rfft(windowed, axis=1)
    mag = np.abs(spec)
    phase = np.angle(spec)

    # Estimate noise spectrum from the quietest 15% of frames
    frame_energy = np.mean(mag**2, axis=1)
    k_quiet = max(2, round(num_frames * 0.15))
    quiet_idx = np.argpartition(frame_energy, k_quiet - 1)[:k_quiet]
    noise_floor = np.median(mag[quiet_idx], axis=0)

    # Soft Wiener-style attenuation with floor so speech never sounds robotic
    floor_gain = 1.0 - 0.65 * strength
    alpha = 1.2 * strength
    clean_mag = np.maximum(mag - alpha * noise_floor[None, :], floor_gain * mag)
    clean_spec = clean_mag * np.exp(1j * phase)
    clean_frames = np.fft.irfft(clean_spec, n=win_len, axis=1) * window[None, :]

    out = np.zeros(len(padded), dtype=np.float64)
    norm = np.zeros(len(padded), dtype=np.float64)
    w2 = (window**2).astype(np.float64)
    for i in range(num_frames):
        pos = i * hop
        out[pos : pos + win_len] += clean_frames[i]
        norm[pos : pos + win_len] += w2

    out = np.divide(out, np.maximum(norm, 1e-8))
    start = win_len // 2
    return out[start : start + len(audio)].astype(np.float32)


def _trim_silence(audio: np.ndarray, sr: int, threshold_db: float = -38.0, pad_sec: float = 0.08) -> np.ndarray:
    """Trim leading and trailing silence while retaining natural breath padding."""
    if len(audio) < int(0.2 * sr):
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio

    frame_len = max(1, int(0.02 * sr))
    hop = max(1, frame_len // 2)
    threshold = peak * (10.0 ** (threshold_db / 20.0))

    active_starts: list[int] = []
    for pos in range(0, len(audio) - frame_len + 1, hop):
        rms = float(np.sqrt(np.mean(audio[pos : pos + frame_len] ** 2)))
        if rms >= threshold:
            active_starts.append(pos)

    if not active_starts:
        return audio

    pad_samples = int(pad_sec * sr)
    start = max(0, active_starts[0] - pad_samples)
    end = min(len(audio), active_starts[-1] + frame_len + pad_samples)
    if end - start < int(0.3 * sr):
        return audio
    return audio[start:end]


def _apply_edge_fades(audio: np.ndarray, sr: int, fade_sec: float = 0.015) -> np.ndarray:
    """Apply short cosine-like linear fade-in/out to prevent clicks at clip edges."""
    fade = min(int(fade_sec * sr), len(audio) // 4)
    if fade <= 1:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out


def enhance_voice_wav(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    highpass_hz: float = 80.0,
    denoise_strength: float = 0.35,
    trim_silence: bool = True,
    target_rms: float = 0.09,
    target_sr: int = 24000,
) -> tuple[float, int, int]:
    """Crop and/or DSP-enhance a reference voice recording for higher-fidelity F5-TTS cloning."""
    data, sr = sf.read(str(src_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)
    sr = int(sr)

    # Optional user crop on waveform first
    if start_sec is not None or end_sec is not None:
        s_idx = max(0, round((start_sec or 0.0) * sr))
        e_idx = len(data) if end_sec is None else min(len(data), round(end_sec * sr))
        if e_idx - s_idx < int(0.3 * sr):
            raise ValueError("Selected crop region must be at least 0.3 seconds long.")
        data = data[s_idx:e_idx]

    # Resample to F5-TTS native rate
    if sr != target_sr and len(data) > 0:
        data = _resample_linear(data, sr, target_sr)
        sr = target_sr

    # 1. Remove DC offset
    if len(data) > 0:
        data = data - float(np.mean(data))

    # 2. High-pass rumble filter
    if highpass_hz > 0:
        data = _highpass_fft(data, sr, highpass_hz)

    # 3. Gentle spectral denoise
    if denoise_strength > 0:
        data = _spectral_denoise(data, sr, denoise_strength)

    # 4. Leading/trailing silence trim
    if trim_silence:
        data = _trim_silence(data, sr)

    # 5. Target RMS loudness normalization + soft peak limiter (-1 dBFS)
    rms = float(np.sqrt(np.mean(data**2))) if len(data) > 0 else 0.0
    if target_rms > 0 and rms > 1e-6:
        gain = min(target_rms / rms, 8.0)
        data = data * gain
    peak = float(np.max(np.abs(data))) if len(data) > 0 else 0.0
    if peak > 0.89:
        data = np.tanh(data / peak * 1.15) * 0.89

    data = _apply_edge_fades(data, sr, fade_sec=0.015)

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), data.astype(np.float32), sr, subtype="PCM_16")
    return inspect_audio(dst)


def merge_snippets_to_wav(
    snippet_paths: list[str | Path],
    output_path: str | Path,
    *,
    pause_seconds: float = 0.25,
    target_sr: int = 24000,
) -> tuple[float, int, int]:
    """Merge multiple short reference snippets into one clean 24 kHz mono WAV for richer zero-shot prompting."""
    if not snippet_paths:
        raise ValueError("Select at least one snippet to merge.")
    segments: list[np.ndarray] = []
    for p in snippet_paths:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        if int(sr) != target_sr:
            data = _resample_linear(data, int(sr), target_sr)
        rms = float(np.sqrt(np.mean(data**2))) if len(data) > 0 else 0.0
        if rms > 1e-6:
            data = np.clip(data * min(0.09 / rms, 6.0), -0.92, 0.92)
        segments.append(_apply_edge_fades(data, target_sr, fade_sec=0.012))

    pause = np.zeros(max(0, round(pause_seconds * target_sr)), dtype=np.float32)
    merged_parts: list[np.ndarray] = []
    for idx, seg in enumerate(segments):
        if idx > 0 and len(pause) > 0:
            merged_parts.append(pause)
        merged_parts.append(seg)

    full = np.concatenate(merged_parts)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), full, target_sr, subtype="PCM_16")
    return inspect_audio(out)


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
