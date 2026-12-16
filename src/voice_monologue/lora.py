from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch import nn

from voice_monologue.audio_utils import _resample_linear

DEFAULT_LORA_TARGETS: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")


class LoRALinear(nn.Module):
    """Lightweight low-rank adapter wrapping a frozen nn.Linear layer via explicit delegation."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(scale)

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    @property
    def effective_scale(self) -> float:
        return (self.alpha / max(self.rank, 1)) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        dropped = self.dropout(x)
        delta = (dropped @ self.lora_A.transpose(0, 1)) @ self.lora_B.transpose(0, 1)
        return out + delta * self.effective_scale


def _resolve_parent_and_attr(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        if isinstance(parent, nn.ModuleList):
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    return parent, parts[-1]


def _set_child(parent: nn.Module, attr: str, module: nn.Module) -> None:
    if isinstance(parent, nn.ModuleList):
        parent[int(attr)] = module
    else:
        setattr(parent, attr, module)


def remove_lora(transformer: nn.Module) -> int:
    """Unwrap all LoRALinear wrappers back to their original frozen nn.Linear layers."""
    wrapped: list[tuple[str, LoRALinear]] = [
        (name, mod) for name, mod in transformer.named_modules() if isinstance(mod, LoRALinear)
    ]
    for name, mod in wrapped:
        parent, attr = _resolve_parent_and_attr(transformer, name)
        _set_child(parent, attr, mod.base)
    return len(wrapped)


def inject_lora(
    transformer: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    scale: float = 1.0,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_TARGETS,
) -> list[str]:
    """Freeze transformer base weights and wrap target attention projections with LoRALinear."""
    remove_lora(transformer)
    for param in transformer.parameters():
        param.requires_grad_(False)

    matched: list[str] = []
    for name, module in list(transformer.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(name.endswith(suffix) for suffix in target_suffixes):
            parent, attr = _resolve_parent_and_attr(transformer, name)
            wrapper = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout, scale=scale)
            _set_child(parent, attr, wrapper)
            matched.append(name)

    if not matched:
        raise RuntimeError(f"No transformer Linear layers matched LoRA targets: {target_suffixes}")
    return matched


def set_lora_scale(transformer: nn.Module, scale: float) -> None:
    """Adjust the runtime influence multiplier for all active LoRA adapters."""
    clamped = float(max(0.0, min(scale, 2.0)))
    for module in transformer.modules():
        if isinstance(module, LoRALinear):
            module.scale = clamped


def extract_lora_state_dict(transformer: nn.Module) -> dict[str, torch.Tensor]:
    """Return a compact CPU state dict containing ONLY LoRA A/B weights."""
    state: dict[str, torch.Tensor] = {}
    for name, module in transformer.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{name}.lora_A"] = module.lora_A.detach().cpu().contiguous()
            state[f"{name}.lora_B"] = module.lora_B.detach().cpu().contiguous()
    return state


def save_lora_checkpoint(
    path: str | Path,
    transformer: nn.Module,
    meta: dict[str, Any],
) -> int:
    """Save compact LoRA adapter weights and metadata to disk; returns file size in KB."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "voice_studio_f5_lora_v1",
        "meta": meta,
        "state_dict": extract_lora_state_dict(transformer),
    }
    torch.save(payload, str(out))
    return max(1, round(out.stat().st_size / 1024))


def apply_lora_checkpoint(
    transformer: nn.Module,
    checkpoint_path: str | Path,
    *,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Load and attach a saved LoRA checkpoint onto transformer at runtime."""
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload or "meta" not in payload:
        raise ValueError("Invalid LoRA checkpoint format.")

    meta = dict(payload["meta"])
    state_dict: dict[str, torch.Tensor] = payload["state_dict"]
    rank = int(meta.get("rank", 8))
    alpha = float(meta.get("alpha", rank * 2))
    targets = tuple(meta.get("target_suffixes", DEFAULT_LORA_TARGETS))

    inject_lora(
        transformer,
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        scale=scale,
        target_suffixes=targets,
    )

    loaded_count = 0
    for name, module in transformer.named_modules():
        if isinstance(module, LoRALinear):
            a_key = f"{name}.lora_A"
            b_key = f"{name}.lora_B"
            if a_key in state_dict and b_key in state_dict:
                with torch.no_grad():
                    module.lora_A.copy_(state_dict[a_key].to(device=module.lora_A.device, dtype=module.lora_A.dtype))
                    module.lora_B.copy_(state_dict[b_key].to(device=module.lora_B.device, dtype=module.lora_B.dtype))
                loaded_count += 1

    if loaded_count == 0:
        remove_lora(transformer)
        raise ValueError("LoRA checkpoint weights did not match current F5-TTS transformer layers.")
    return meta


MIN_LORA_CLIP_SEC = 1.0
MAX_LORA_CLIP_SEC = 12.5


def _load_training_samples(
    samples: list[tuple[Path, str]],
    target_sr: int = 24000,
    max_clip_sec: float = MAX_LORA_CLIP_SEC,
) -> tuple[list[tuple[torch.Tensor, str, float]], float]:
    """Load and validate (audio_tensor, pinyin_text, duration_sec) tuples for LoRA training."""
    from f5_tts.model.utils import convert_char_to_pinyin

    prepared: list[tuple[torch.Tensor, str, float]] = []
    total_sec = 0.0

    for audio_path, raw_text in samples:
        clean_text = raw_text.strip()
        if not clean_text or not audio_path.exists():
            continue
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        if int(sr) != target_sr:
            data = _resample_linear(data, int(sr), target_sr)
        dur = len(data) / target_sr
        if dur < MIN_LORA_CLIP_SEC:
            raise ValueError(
                f"Clip '{audio_path.name}' is too short ({dur:.2f}s). "
                f"LoRA training requires clips between {MIN_LORA_CLIP_SEC:.0f}s and {max_clip_sec:.1f}s (ideal: 6-12s)."
            )
        if dur > max_clip_sec:
            raise ValueError(
                f"Clip '{audio_path.name}' is too long ({dur:.2f}s). "
                f"LoRA training requires clips <= {max_clip_sec:.1f}s (ideal: 6-12s) for accurate alignment - "
                "crop it in 'Clean & Crop' or split into shorter 6-12s snippets."
            )
        rms = float(np.sqrt(np.mean(data**2)))
        if rms > 1e-6:
            data = np.clip(data * min(0.1 / rms, 5.0), -0.95, 0.95)
        total_sec += dur
        pinyin_text = convert_char_to_pinyin([clean_text])[0]
        prepared.append((torch.from_numpy(data.astype(np.float32)), pinyin_text, dur))

    if not prepared:
        raise ValueError("No valid audio/transcript snippets found for LoRA training.")
    return prepared, round(total_sec, 2)


def train_voice_lora(
    cfm_model: nn.Module,
    samples: list[tuple[Path, str]],
    *,
    output_path: str | Path,
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 80,
    learning_rate: float = 1.5e-4,
    target_sr: int = 24000,
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune lightweight LoRA attention adapters on a user's voice snippets using F5-TTS CFM loss."""
    prepared, total_audio_sec = _load_training_samples(samples, target_sr=target_sr)

    device = next(cfm_model.parameters()).device
    transformer = cfm_model.transformer

    # Freeze entire CFM model, then inject trainable LoRA adapters into DiT attention projections
    for p in cfm_model.parameters():
        p.requires_grad_(False)

    matched_layers = inject_lora(
        transformer,
        rank=rank,
        alpha=alpha,
        dropout=0.05,
        scale=1.0,
        target_suffixes=DEFAULT_LORA_TARGETS,
    )

    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in lora_params)

    optimizer = torch.optim.AdamW(lora_params, lr=learning_rate, weight_decay=0.01)
    warmup_steps = max(2, min(10, steps // 8))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, steps - warmup_steps)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    cfm_model.train()
    rng = np.random.default_rng(42)
    best_loss = float("inf")
    last_loss = 0.0
    t0 = time.monotonic()

    try:
        for step in range(1, steps + 1):
            idx = int(rng.integers(0, len(prepared)))
            wave_1d, text_item, _ = prepared[idx]

            # Add subtle random start jitter (+/- 40ms) on longer clips for better small-snippet generalization
            if len(wave_1d) > int(1.5 * target_sr):
                max_shift = int(0.04 * target_sr)
                shift = int(rng.integers(0, max_shift + 1))
                if shift > 0:
                    wave_1d = wave_1d[shift:]

            wave_batch = wave_1d.unsqueeze(0).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = cfm_model(inp=wave_batch, text=[text_item])
            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            last_loss = float(loss.detach().cpu().item())
            best_loss = min(best_loss, last_loss)

            if step % 10 == 0:
                if device.type == "mps" and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if progress_cb is not None and (step == 1 or step % 2 == 0 or step == steps):
                progress_cb(step, steps, last_loss)

        elapsed_sec = round(time.monotonic() - t0, 2)
        meta: dict[str, Any] = {
            "rank": int(rank),
            "alpha": float(alpha),
            "steps": int(steps),
            "learning_rate": float(learning_rate),
            "final_loss": round(last_loss, 4),
            "best_loss": round(best_loss if math.isfinite(best_loss) else last_loss, 4),
            "snippet_count": len(prepared),
            "total_audio_sec": total_audio_sec,
            "trainable_params": int(trainable_count),
            "adapted_layers": len(matched_layers),
            "target_suffixes": list(DEFAULT_LORA_TARGETS),
            "elapsed_sec": elapsed_sec,
        }
        size_kb = save_lora_checkpoint(output_path, transformer, meta)
        meta["size_kb"] = size_kb
        return meta
    finally:
        cfm_model.eval()
        remove_lora(transformer)
        if device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
