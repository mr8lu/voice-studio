from __future__ import annotations

import gc
import logging
import os
import random
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .hardware_limits import HardwareLimits, get_hardware_limits

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERSION_FILE = PROJECT_ROOT / "VERSION"
DEFAULT_REF_FILE = PROJECT_ROOT / "my_voice.wav"


def get_version() -> str:
    """Return the release version from the root VERSION file or installed package metadata."""
    try:
        if VERSION_FILE.is_file():
            raw = VERSION_FILE.read_text(encoding="utf-8").strip()
            if raw:
                return raw.removeprefix("v")
    except OSError:
        pass
    try:
        return pkg_version("voice-monologue")
    except PackageNotFoundError:
        return "0.3.1"
DEFAULT_REF_TEXT = (
    "You notice the quiet details first, before anyone speaks. "
    "Then you see where shortcuts weaken the whole thing, "
    "and only what truly holds earns respect."
)

# Backwards-compatible defaults derived dynamically from current OS/hardware limits
IDEAL_MIN_REF_SEC = 6.0
IDEAL_MAX_REF_SEC = 12.0


def validate_reference_duration(
    ref_path: str | Path,
    *,
    max_sec: float | None = None,
    limits: HardwareLimits | None = None,
) -> float:
    """Validate reference audio duration against dynamic OS/hardware safety bounds."""
    hw = limits or get_hardware_limits()
    cap = float(max_sec if max_sec is not None else hw.max_safe_ref_sec)
    path = Path(ref_path).resolve()
    info = sf.info(str(path))
    duration = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    if duration <= 0.0:
        raise ValueError("Reference audio has zero duration.")
    if duration > cap:
        raise ValueError(
            f"Reference audio is too long ({duration:.1f}s) for {hw.chip} ({hw.memory_gb:.0f} GB "
            f"{hw.memory_kind}, safe limit {cap:.0f}s; ideal {hw.ideal_min_ref_sec:.0f}-{hw.ideal_max_ref_sec:.0f}s). "
            "Use 'Auto-Prepare (Crop & Transcribe)' to trim this voice to a clean 8-12s clip first."
        )
    return duration


def format_ref_text(ref_text: str) -> str:
    text = ref_text.strip()
    if not text:
        return ""
    if not text.endswith(". ") and not text.endswith("。"):
        if text.endswith("."):
            text += " "
        else:
            text += ". "
    return text


@dataclass(frozen=True)
class EditRegion:
    """Time span inside an existing take to regenerate via F5-TTS mel infilling."""

    start_sec: float
    end_sec: float
    fix_duration_sec: float | None = None


def validate_edit_regions(regions: list[EditRegion], audio_duration_sec: float) -> list[EditRegion]:
    """Validate and sort edit regions so they stay within audio bounds and do not overlap."""
    if not regions:
        raise ValueError("At least one edit region is required.")
    if audio_duration_sec <= 0:
        raise ValueError("Source audio has zero duration.")

    ordered = sorted(regions, key=lambda r: (r.start_sec, r.end_sec))
    prev_end = -1.0
    for region in ordered:
        if region.start_sec < 0:
            raise ValueError(f"Edit region start ({region.start_sec:.2f}s) cannot be negative.")
        if region.end_sec <= region.start_sec:
            raise ValueError(
                f"Edit region end ({region.end_sec:.2f}s) must be greater than start ({region.start_sec:.2f}s)."
            )
        if region.end_sec > audio_duration_sec + 0.05:
            raise ValueError(
                f"Edit region end ({region.end_sec:.2f}s) exceeds audio duration ({audio_duration_sec:.2f}s)."
            )
        if region.start_sec < prev_end:
            raise ValueError("Edit regions cannot overlap. Merge or separate overlapping spans.")
        if region.fix_duration_sec is not None and region.fix_duration_sec <= 0.05:
            raise ValueError("Custom target duration must be greater than 0.05 seconds.")
        prev_end = region.end_sec
    return ordered


class VoiceEngine:
    """Lazy-loading, memory-conscious F5-TTS engine shared across all voice profiles.

    Keeps RAM/GPU usage near zero while browsing, recording, or editing metadata,
    loads the F5-TTS weights only on synthesis/fine-tuning, and can unload cleanly
    when idle or requested by the user.
    """

    def __init__(
        self,
        *,
        model_name: str = "F5TTS_v1_Base",
        device: str | None = None,
        idle_timeout_seconds: float = 300.0,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.idle_timeout_seconds = idle_timeout_seconds
        self._lock = threading.RLock()
        self._tts: Any = None
        self._loaded_device: str | None = None
        self._last_used_at: float | None = None
        self._active_lora_path: str | None = None
        self._active_lora_mtime: float | None = None
        self._busy = False

    @property
    def is_loaded(self) -> bool:
        return self._tts is not None

    @property
    def is_busy(self) -> bool:
        return self._busy

    def status(self) -> dict[str, Any]:
        # Lock-free atomic attribute reads so /api/jobs and /api/health stay
        # responsive while long-running synthesis or LoRA training holds _lock.
        tts = self._tts
        last_used_at = self._last_used_at
        active_lora_path = self._active_lora_path
        idle_sec = None
        if last_used_at is not None and tts is not None:
            idle_sec = round(max(0.0, time.monotonic() - last_used_at), 1)
        return {
            "model": self.model_name,
            "loaded": tts is not None,
            "busy": self._busy,
            "device": self._loaded_device or self.requested_device or "auto",
            "idle_seconds": idle_sec,
            "idle_timeout_seconds": self.idle_timeout_seconds,
            "active_lora": Path(active_lora_path).name if active_lora_path else None,
        }

    def ensure_loaded(self, progress_cb: Callable[[str], None] | None = None) -> Any:
        with self._lock:
            if self._tts is not None:
                self._last_used_at = time.monotonic()
                return self._tts

            if progress_cb:
                progress_cb("Loading F5-TTS model into memory...")
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            from f5_tts.api import F5TTS

            self._tts = F5TTS(model=self.model_name, device=self.requested_device)
            self._loaded_device = str(self._tts.device)
            self._last_used_at = time.monotonic()
            return self._tts

    def _sync_lora(
        self,
        tts: Any,
        lora_path: str | Path | None,
        lora_scale: float = 1.0,
    ) -> None:
        """Hot-swap or clear a lightweight LoRA adapter on the loaded DiT transformer."""
        from .lora import apply_lora_checkpoint, remove_lora, set_lora_scale

        transformer = tts.ema_model.transformer
        if lora_path is None or lora_scale <= 0.0:
            if self._active_lora_path is not None:
                remove_lora(transformer)
                self._active_lora_path = None
                self._active_lora_mtime = None
            return

        resolved = Path(lora_path).resolve()
        if not resolved.exists():
            if self._active_lora_path is not None:
                remove_lora(transformer)
                self._active_lora_path = None
                self._active_lora_mtime = None
            return

        mtime = resolved.stat().st_mtime
        key = str(resolved)
        if self._active_lora_path == key and self._active_lora_mtime == mtime:
            set_lora_scale(transformer, lora_scale)
            return

        apply_lora_checkpoint(transformer, resolved, scale=lora_scale)
        self._active_lora_path = key
        self._active_lora_mtime = mtime

    def unload(self) -> bool:
        """Unload model weights and release MPS/CUDA/Python memory."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._busy:
                return False
            if self._tts is None:
                return True

            self._tts = None
            self._last_used_at = None
            self._active_lora_path = None
            self._active_lora_mtime = None
            gc.collect()
            try:
                import torch

                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except (ImportError, RuntimeError) as exc:
                logger.debug("Skipping accelerator cache cleanup: %s", exc)
            return True
        finally:
            self._lock.release()

    def maybe_unload_if_idle(self) -> bool:
        if self._tts is None or self._busy or self.idle_timeout_seconds <= 0:
            return False
        if self._last_used_at is None:
            return False
        if (time.monotonic() - self._last_used_at) >= self.idle_timeout_seconds:
            return self.unload()
        return False

    def train_lora(
        self,
        samples: list[tuple[Path, str]],
        output_path: str | Path,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        steps: int = 80,
        learning_rate: float = 1.5e-4,
        use_rl: bool = True,
        kl_beta: float = 0.04,
        progress_cb: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Train a compact LoRA adapter for a single voice using its collected reference snippets."""
        from .lora import remove_lora, train_voice_lora

        with self._lock:
            self._busy = True
            try:
                tts = self.ensure_loaded(progress_cb=progress_cb)
                if self._active_lora_path is not None:
                    remove_lora(tts.ema_model.transformer)
                    self._active_lora_path = None
                    self._active_lora_mtime = None

                mode_label = "RL-LoRA" if use_rl else "LoRA"
                if progress_cb:
                    progress_cb(
                        f"Training {mode_label} adapter ({len(samples)} clip{'s' if len(samples) != 1 else ''}, "
                        f"rank {rank}, {steps} steps)..."
                    )

                def _step_cb(step: int, total: int, loss_val: float) -> None:
                    msg = f"{mode_label} step {step}/{total} (flow loss {loss_val:.4f})..."
                    logger.info(msg)
                    if progress_cb:
                        progress_cb(msg)

                meta = train_voice_lora(
                    tts.ema_model,
                    samples,
                    output_path=output_path,
                    rank=rank,
                    alpha=alpha,
                    steps=steps,
                    learning_rate=learning_rate,
                    target_sr=int(tts.target_sample_rate),
                    use_rl=use_rl,
                    kl_beta=kl_beta,
                    progress_cb=_step_cb,
                    cancel_check=cancel_check,
                )
                self._last_used_at = time.monotonic()
                return meta
            finally:
                self._busy = False

    def synthesize(
        self,
        ref_file: str | Path,
        ref_text: str,
        gen_text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
        cfg_strength: float = 2.0,
        nfe_step: int = 24,
        target_rms: float = 0.1,
        cross_fade_duration: float = 0.15,
        sway_sampling_coef: float = -1.0,
        fix_duration: float | None = None,
        remove_silence: bool = False,
        file_wave: str | Path | None = None,
        lora_path: str | Path | None = None,
        lora_scale: float = 1.0,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Generate speech matching ref_file + ref_text and return (wav, sample_rate, seed_used)."""
        ref_path = Path(ref_file).resolve()
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")
        validate_reference_duration(ref_path)
        clean_gen = gen_text.strip()
        if not clean_gen:
            raise ValueError("Generation text cannot be empty.")

        with self._lock:
            self._busy = True
            try:
                tts = self.ensure_loaded(progress_cb=progress_cb)
                self._sync_lora(tts, lora_path, lora_scale)
                if progress_cb:
                    progress_cb("Synthesizing audio..." + (" (LoRA active)" if lora_path and lora_scale > 0 else ""))

                import torch
                import tqdm
                from f5_tts.infer.utils_infer import (
                    chunk_text,
                    infer_batch_process,
                    remove_silence_for_generated_wav,
                )
                from f5_tts.model.utils import seed_everything

                actual_seed = random.randint(0, 2_147_483_647) if seed is None else int(seed)
                seed_everything(actual_seed)
                tts.seed = actual_seed

                formatted_ref = format_ref_text(ref_text)
                audio_np, ref_sr = sf.read(str(ref_path), dtype="float32", always_2d=True)
                audio_tensor = torch.from_numpy(audio_np.T.copy())
                ref_duration = max(0.1, audio_tensor.shape[-1] / float(ref_sr))
                max_chars = max(
                    1,
                    int(len(formatted_ref.encode("utf-8")) / ref_duration * max(1.0, 30.0 - ref_duration) * speed),
                )
                gen_text_batches = chunk_text(clean_gen, max_chars=max_chars)
                if not gen_text_batches:
                    raise ValueError("Generation text produced no synthesizable chunks.")

                wav, sr, _spec = next(
                    infer_batch_process(
                        (audio_tensor, int(ref_sr)),
                        formatted_ref,
                        gen_text_batches,
                        tts.ema_model,
                        tts.vocoder,
                        mel_spec_type=tts.mel_spec_type,
                        progress=tqdm,
                        target_rms=target_rms,
                        cross_fade_duration=cross_fade_duration,
                        nfe_step=nfe_step,
                        cfg_strength=cfg_strength,
                        sway_sampling_coef=sway_sampling_coef,
                        speed=speed,
                        fix_duration=fix_duration,
                        device=tts.device,
                    )
                )
                if wav is None:
                    raise RuntimeError("F5-TTS synthesis returned empty audio output.")

                if file_wave is not None:
                    out_path = Path(file_wave)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_path), wav, sr, subtype="PCM_16")
                    if remove_silence:
                        remove_silence_for_generated_wav(str(out_path))

                self._last_used_at = time.monotonic()
                return wav, int(sr), actual_seed
            finally:
                self._busy = False

    def edit_speech(
        self,
        audio_path: str | Path,
        target_text: str,
        edit_regions: list[EditRegion],
        *,
        seed: int | None = None,
        cfg_strength: float = 2.0,
        nfe_step: int = 32,
        sway_sampling_coef: float = -1.0,
        target_rms: float = 0.1,
        file_wave: str | Path | None = None,
        lora_path: str | Path | None = None,
        lora_scale: float = 1.0,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """In-place word/phrase fine-tuning using F5-TTS mel-domain infilling.

        Preserves all audio outside `edit_regions` while regenerating only the masked
        intervals to match `target_text` seamlessly in the speaker's voice.
        """
        src_path = Path(audio_path).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Source audio not found: {src_path}")
        clean_text = target_text.strip()
        if not clean_text:
            raise ValueError("Target transcript cannot be empty.")

        info = sf.info(str(src_path))
        audio_duration = info.frames / info.samplerate if info.samplerate > 0 else 0.0
        hw = get_hardware_limits()
        if audio_duration > hw.max_safe_edit_sec:
            raise ValueError(
                f"Source take is too long for word-level fine-tuning ({audio_duration:.1f}s; "
                f"safe limit for {hw.chip} {hw.memory_gb:.0f} GB is {hw.max_safe_edit_sec:.0f}s). "
                "Split long scripts into shorter parts in Script Studio first."
            )
        ordered_regions = validate_edit_regions(edit_regions, audio_duration)

        with self._lock:
            self._busy = True
            try:
                tts = self.ensure_loaded(progress_cb=progress_cb)
                self._sync_lora(tts, lora_path, lora_scale)
                if progress_cb:
                    progress_cb("Fine-tuning selected word region(s)...")

                import torch
                import torch.nn.functional as F
                import torchaudio
                from f5_tts.model.utils import convert_char_to_pinyin, seed_everything

                actual_seed = random.randint(0, 2_147_483_647) if seed is None else int(seed)
                seed_everything(actual_seed)

                model = tts.ema_model
                vocoder = tts.vocoder
                device = tts.device
                target_sr = int(tts.target_sample_rate)
                mel_spec = model.mel_spec
                hop_length = int(mel_spec.hop_length)
                n_mel_channels = int(mel_spec.n_mel_channels)

                audio_np, sr = sf.read(str(src_path), dtype="float32", always_2d=False)
                if audio_np.ndim > 1:
                    audio_np = np.mean(audio_np, axis=1, dtype=np.float32)
                audio = torch.from_numpy(audio_np).unsqueeze(0)

                rms = torch.sqrt(torch.mean(torch.square(audio)))
                if rms < target_rms and rms > 0:
                    audio = audio * target_rms / rms
                if int(sr) != target_sr:
                    resampler = torchaudio.transforms.Resample(int(sr), target_sr)
                    audio = resampler(audio)

                audio = audio.to(device)
                with torch.inference_mode():
                    original_mel = model.mel_spec(audio)  # (1, n_mel, n_frames)
                    original_mel = original_mel.permute(0, 2, 1)  # (1, n_frames, n_mel)
                    total_frames = int(original_mel.shape[1])

                    offset_frame = 0
                    mel_cond = torch.zeros(1, 0, n_mel_channels, device=device)
                    edit_mask = torch.zeros(1, 0, dtype=torch.bool, device=device)

                    for region in ordered_regions:
                        start_frame = max(offset_frame, min(total_frames, round(region.start_sec * target_sr / hop_length)))
                        end_frame = max(start_frame + 1, min(total_frames, round(region.end_sec * target_sr / hop_length)))
                        part_dur_sec = (
                            region.fix_duration_sec
                            if region.fix_duration_sec is not None
                            else (region.end_sec - region.start_sec)
                        )
                        part_dur_frames = max(1, round(part_dur_sec * target_sr / hop_length))
                        keep_frames = max(0, start_frame - offset_frame)

                        mel_cond = torch.cat(
                            (
                                mel_cond,
                                original_mel[:, offset_frame:start_frame, :],
                                torch.zeros(1, part_dur_frames, n_mel_channels, device=device),
                            ),
                            dim=1,
                        )
                        edit_mask = torch.cat(
                            (
                                edit_mask,
                                torch.ones(1, keep_frames, dtype=torch.bool, device=device),
                                torch.zeros(1, part_dur_frames, dtype=torch.bool, device=device),
                            ),
                            dim=-1,
                        )
                        offset_frame = end_frame

                    mel_cond = torch.cat((mel_cond, original_mel[:, offset_frame:, :]), dim=1)
                    edit_mask = F.pad(edit_mask, (0, mel_cond.shape[1] - edit_mask.shape[-1]), value=True)

                    final_text_list = convert_char_to_pinyin([clean_text])
                    duration_frames = int(mel_cond.shape[1])

                    generated, _trajectory = model.sample(
                        cond=mel_cond,
                        text=final_text_list,
                        duration=duration_frames,
                        steps=nfe_step,
                        cfg_strength=cfg_strength,
                        sway_sampling_coef=sway_sampling_coef,
                        seed=actual_seed,
                        edit_mask=edit_mask,
                    )

                    generated = generated.to(torch.float32)
                    gen_mel_spec = generated.permute(0, 2, 1)
                    if tts.mel_spec_type == "vocos":
                        generated_wave = vocoder.decode(gen_mel_spec).cpu()
                    else:
                        generated_wave = vocoder(gen_mel_spec).squeeze(0).cpu()

                    if rms < target_rms and rms > 0:
                        generated_wave = generated_wave * rms / target_rms

                wav_np = generated_wave.squeeze().numpy().astype(np.float32)
                if file_wave is not None:
                    out_path = Path(file_wave)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_path), wav_np, target_sr, subtype="PCM_16")

                self._last_used_at = time.monotonic()
                return wav_np, target_sr, actual_seed
            finally:
                self._busy = False


class VoiceModel:
    """Backwards-compatible wrapper bound to a single reference clip and transcript."""

    def __init__(
        self,
        ref_file: str | Path = DEFAULT_REF_FILE,
        ref_text: str = DEFAULT_REF_TEXT,
        model: str = "F5TTS_v1_Base",
        device: str | None = None,
    ) -> None:
        self.ref_file = Path(ref_file).resolve()
        if not self.ref_file.exists():
            raise FileNotFoundError(f"Reference audio not found: {self.ref_file}")
        self.ref_text = format_ref_text(ref_text)
        self.engine = VoiceEngine(model_name=model, device=device)

    def infer(
        self,
        gen_text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
        cfg_strength: float = 2.0,
        nfe_step: int = 32,
        target_rms: float = 0.1,
        cross_fade_duration: float = 0.15,
        sway_sampling_coef: float = -1.0,
        fix_duration: float | None = None,
        remove_silence: bool = False,
        file_wave: str | Path | None = None,
    ) -> tuple[np.ndarray, int, int]:
        return self.engine.synthesize(
            self.ref_file,
            self.ref_text,
            gen_text,
            seed=seed,
            speed=speed,
            cfg_strength=cfg_strength,
            nfe_step=nfe_step,
            target_rms=target_rms,
            cross_fade_duration=cross_fade_duration,
            sway_sampling_coef=sway_sampling_coef,
            fix_duration=fix_duration,
            remove_silence=remove_silence,
            file_wave=file_wave,
        )

    def edit_speech(
        self,
        audio_path: str | Path,
        target_text: str,
        edit_regions: list[EditRegion],
        *,
        seed: int | None = None,
        cfg_strength: float = 2.0,
        nfe_step: int = 32,
        sway_sampling_coef: float = -1.0,
        target_rms: float = 0.1,
        file_wave: str | Path | None = None,
    ) -> tuple[np.ndarray, int, int]:
        return self.engine.edit_speech(
            audio_path,
            target_text,
            edit_regions,
            seed=seed,
            cfg_strength=cfg_strength,
            nfe_step=nfe_step,
            sway_sampling_coef=sway_sampling_coef,
            target_rms=target_rms,
            file_wave=file_wave,
        )

    def generate_monologue(
        self,
        chunks: Iterable[str],
        *,
        output_dir: str | Path = ".",
        prefix: str = "monologue_part",
        combined_filename: str | None = "monologue_full.wav",
        pause_seconds: float = 0.45,
        seed: int | None = 42,
        speed: float = 1.0,
        cfg_strength: float = 2.0,
        nfe_step: int = 32,
        parts: set[int] | None = None,
        stitch_only: bool = False,
    ) -> list[Path]:
        """Generate numbered WAV files for monologue chunks (or a subset) and stitch master."""
        from .audio_utils import stitch_wav_files

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        chunk_list = list(chunks)

        written: list[Path] = []
        part_paths: list[Path] = []

        for i, text in enumerate(chunk_list, start=1):
            part_path = out_dir / f"{prefix}_{i:02d}.wav"
            part_paths.append(part_path)
            if stitch_only:
                continue
            if parts is not None and i not in parts:
                continue
            chunk_seed = None if seed is None else seed + i - 1
            self.infer(
                text,
                seed=chunk_seed,
                speed=speed,
                cfg_strength=cfg_strength,
                nfe_step=nfe_step,
                file_wave=part_path,
            )
            written.append(part_path)

        if combined_filename and part_paths and all(p.exists() for p in part_paths):
            full_path = out_dir / combined_filename
            stitch_wav_files(part_paths, full_path, pause_seconds=pause_seconds)
            written.append(full_path)

        return written
