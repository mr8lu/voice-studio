from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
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
        # Always keep trainable LoRA A/B weights in float32 so AdamW never underflows on fp16/bf16 backbones
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    @property
    def effective_scale(self) -> float:
        return (self.alpha / max(self.rank, 1)) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        dropped = self.dropout(x).to(dtype=torch.float32)
        delta = (dropped @ self.lora_A.transpose(0, 1)) @ self.lora_B.transpose(0, 1)
        return out + (delta * self.effective_scale).to(dtype=out.dtype)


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
    state_dict = extract_lora_state_dict(transformer)
    save_file(
        state_dict,
        str(out),
        metadata={
            "format": "voice_studio_f5_lora_v2",
            "meta_json": json.dumps(meta),
        },
    )
    return max(1, round(out.stat().st_size / 1024))


def _load_lora_payload(checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load LoRA metadata and tensors from safetensors (v2) or legacy PyTorch (v1) checkpoints."""
    with checkpoint_path.open("rb") as fh:
        magic = fh.read(4)

    if magic[:2] != b"PK":
        try:
            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as sf_reader:
                header_meta = sf_reader.metadata() or {}
            raw_meta = header_meta.get("meta_json")
            if not raw_meta:
                raise ValueError("Invalid LoRA checkpoint format.")
            parsed_meta = dict(json.loads(raw_meta))
            tensors = load_file(str(checkpoint_path), device="cpu")
            return parsed_meta, tensors
        except (SafetensorError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("Invalid LoRA checkpoint format.") from exc

    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload or "meta" not in payload:
        raise ValueError("Invalid LoRA checkpoint format.")
    return dict(payload["meta"]), payload["state_dict"]


def apply_lora_checkpoint(
    transformer: nn.Module,
    checkpoint_path: str | Path,
    *,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Load and attach a saved LoRA checkpoint onto transformer at runtime."""
    meta, state_dict = _load_lora_payload(Path(checkpoint_path))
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


def compute_clip_quality_reward(wave_np: np.ndarray, sr: int, raw_text: str) -> float:
    """Score a training clip's acoustic SNR, dynamic headroom, and prosodic speaking rate in [0.55, 1.35]."""
    dur = len(wave_np) / max(sr, 1)
    if dur <= 0.1 or len(wave_np) < 64:
        return 0.6

    frame_len = max(64, round(0.025 * sr))
    n_frames = len(wave_np) // frame_len
    if n_frames >= 4:
        frames = wave_np[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
        p90 = float(np.percentile(frame_rms, 90))
        p15 = float(np.percentile(frame_rms, 15))
        snr_ratio = p90 / max(p15, 1e-4)
        snr_bonus = min(0.22, math.log10(max(1.0, snr_ratio)) * 0.14)
    else:
        snr_bonus = 0.05

    clip_frac = float(np.mean(np.abs(wave_np) > 0.94))
    clip_penalty = min(0.25, clip_frac * 12.0)

    chars_per_sec = len(raw_text.strip()) / max(dur, 0.5)
    # Natural English conversational cadence clusters near 11-18 chars/sec
    pace_penalty = min(0.20, abs(chars_per_sec - 14.5) * 0.015)
    dur_bonus = 0.10 if 5.0 <= dur <= 11.5 else 0.0

    reward = 1.0 + snr_bonus + dur_bonus - clip_penalty - pace_penalty
    return round(float(max(0.55, min(1.35, reward))), 4)


def _load_training_samples(
    samples: list[tuple[Path, str]],
    target_sr: int = 24000,
    max_clip_sec: float = MAX_LORA_CLIP_SEC,
) -> tuple[list[tuple[torch.Tensor, str, float, float]], float]:
    """Load and validate (audio_tensor, pinyin_text, duration_sec, quality_reward) tuples for training."""
    from f5_tts.model.utils import convert_char_to_pinyin

    prepared: list[tuple[torch.Tensor, str, float, float]] = []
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
        quality_reward = compute_clip_quality_reward(data, target_sr, clean_text)
        rms = float(np.sqrt(np.mean(data**2)))
        if rms > 1e-6:
            data = np.clip(data * min(0.1 / rms, 5.0), -0.95, 0.95)
        total_sec += dur
        pinyin_text = convert_char_to_pinyin([clean_text])[0]
        prepared.append((torch.from_numpy(data.astype(np.float32)), pinyin_text, dur, quality_reward))

    if not prepared:
        raise ValueError("No valid audio/transcript snippets found for LoRA training.")
    return prepared, round(total_sec, 2)


def _paired_rl_flow_step(
    cfm_model: nn.Module,
    transformer: nn.Module,
    wave_batch: torch.Tensor,
    text_item: list[str] | str,
    *,
    clip_reward: float,
    kl_beta: float,
    precomputed_mel: torch.Tensor | None = None,
    precomputed_text: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute paired reference-vs-policy flow matching objective with cosine reward and KL trust-region.

    Returns `(total_loss, raw_policy_mse, step_reward, ref_mse)`.
    """
    text_batch = [text_item]

    if hasattr(cfm_model, "mel_spec") and hasattr(cfm_model, "frac_lengths_mask"):
        from contextlib import nullcontext

        from f5_tts.model.utils import (
            lens_to_mask,
            list_str_to_idx,
            list_str_to_tensor,
            mask_from_frac_lengths,
        )

        if precomputed_mel is not None:
            mel = precomputed_mel
        else:
            with torch.no_grad():
                mel = cfm_model.mel_spec(wave_batch).permute(0, 2, 1)
        batch, seq_len = mel.shape[:2]
        dtype = mel.dtype
        device = mel.device

        if precomputed_text is not None:
            text_tensor = precomputed_text
        else:
            vocab_map = getattr(cfm_model, "vocab_char_map", None)
            if vocab_map is not None:
                text_tensor = list_str_to_idx(text_batch, vocab_map).to(device)
            else:
                text_tensor = list_str_to_tensor(text_batch).to(device)

        lens = torch.full((batch,), seq_len, device=device)
        mask = lens_to_mask(lens, length=seq_len)
        frac_lengths = torch.zeros((batch,), device=device).float().uniform_(*cfm_model.frac_lengths_mask)
        rand_span_mask = mask_from_frac_lengths(lens, frac_lengths) & mask

        x1 = mel
        x0 = torch.randn_like(x1)
        time_t = torch.rand((batch,), dtype=dtype, device=device)
        t_exp = time_t.unsqueeze(-1).unsqueeze(-1)
        phi = (1.0 - t_exp) * x0 + t_exp * x1
        flow = x1 - x0
        cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)

        audio_drop_prob = float(getattr(cfm_model, "audio_drop_prob", 0.3))
        cond_drop_prob = float(getattr(cfm_model, "cond_drop_prob", 0.2))
        drop_audio_cond = random.random() < audio_drop_prob
        if random.random() < cond_drop_prob:
            drop_audio_cond = True
            drop_text = True
        else:
            drop_text = False

        def _amp_ctx() -> Any:
            if device.type in ("mps", "cuda"):
                return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            return nullcontext()

        # Frozen base reference policy evaluation (pi_ref) on identical flow noise & span mask
        with torch.no_grad(), _amp_ctx():
            set_lora_scale(transformer, 0.0)
            pred_ref = transformer(
                x=phi,
                cond=cond,
                text=text_tensor,
                time=time_t,
                drop_audio_cond=drop_audio_cond,
                drop_text=drop_text,
                mask=mask,
            )
            target_span = flow[rand_span_mask].float()
            ref_span = pred_ref[rand_span_mask].float()
            ref_mse_val = float(F.mse_loss(ref_span, target_span).detach().cpu().item())

        # Active adapted policy evaluation (pi_theta)
        set_lora_scale(transformer, 1.0)
        with _amp_ctx():
            pred_pol = transformer(
                x=phi,
                cond=cond,
                text=text_tensor,
                time=time_t,
                drop_audio_cond=drop_audio_cond,
                drop_text=drop_text,
                mask=mask,
            )
        pol_span = pred_pol[rand_span_mask].float()
        pol_mse = F.mse_loss(pol_span, target_span)
        cos_align = F.cosine_similarity(pol_span, target_span, dim=-1).mean()
        kl_penalty = F.mse_loss(pol_span, ref_span.detach())

        pol_mse_val = float(pol_mse.detach().cpu().item())
        rel_gap = max(-1.5, min(1.5, (pol_mse_val - ref_mse_val) / (ref_mse_val + 0.05)))
        adv_weight = max(0.35, min(2.2, clip_reward * (1.0 + 0.45 * math.tanh(rel_gap))))

        rel_gain = max(-1.0, min(1.0, (ref_mse_val - pol_mse_val) / (ref_mse_val + 1e-4)))
        cos_val = float(cos_align.detach().cpu().item())
        step_reward = clip_reward * (rel_gain + 0.5 * cos_val)

        total_loss = adv_weight * pol_mse + 0.08 * (1.0 - cos_align) + kl_beta * kl_penalty
        return total_loss, pol_mse_val, step_reward, ref_mse_val

    # Fallback path for synthetic/mock nn.Module test harnesses without CFM mel_spec internals
    with torch.no_grad():
        set_lora_scale(transformer, 0.0)
        ref_loss, _, _ = cfm_model(inp=wave_batch, text=text_batch)
        ref_mse_val = float(ref_loss.detach().cpu().item())

    set_lora_scale(transformer, 1.0)
    pol_loss, _, _ = cfm_model(inp=wave_batch, text=text_batch)
    pol_mse_val = float(pol_loss.detach().cpu().item())
    rel_gain = max(-1.0, min(1.0, (ref_mse_val - pol_mse_val) / (ref_mse_val + 1e-4)))
    adv_weight = max(0.35, min(2.2, clip_reward * (1.0 - 0.35 * rel_gain)))
    return adv_weight * pol_loss, pol_mse_val, clip_reward * (0.5 + rel_gain), ref_mse_val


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
    use_rl: bool = True,
    kl_beta: float = 0.04,
    progress_cb: Callable[[int, int, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Fine-tune lightweight LoRA attention adapters on a voice's clips using Flow-RL or supervised CFM."""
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

    precomputed_texts: list[torch.Tensor | None] = [None] * len(prepared)
    if hasattr(cfm_model, "mel_spec") and hasattr(cfm_model, "frac_lengths_mask"):
        from f5_tts.model.utils import list_str_to_idx, list_str_to_tensor

        vocab_map = getattr(cfm_model, "vocab_char_map", None)
        for i, (_w, txt_item, _d, _r) in enumerate(prepared):
            if vocab_map is not None:
                precomputed_texts[i] = list_str_to_idx([txt_item], vocab_map).to(device)
            else:
                precomputed_texts[i] = list_str_to_tensor([txt_item]).to(device)

    cfm_model.train()
    rng = np.random.default_rng(42)
    n_clips = len(prepared)
    clip_priors = np.array([item[3] for item in prepared], dtype=np.float64)
    visit_counts = np.zeros(n_clips, dtype=np.float64)
    gap_ema = np.full(n_clips, 0.25, dtype=np.float64)

    best_loss = float("inf")
    last_loss = 0.0
    rewards_history: list[float] = []
    ref_losses: list[float] = []
    pol_losses: list[float] = []
    completed_steps = 0
    t0 = time.monotonic()

    try:
        for step in range(1, steps + 1):
            if cancel_check is not None and cancel_check():
                raise RuntimeError("Training cancelled by user.")

            if use_rl and n_clips > 1:
                # UCB + quality-prioritized multi-armed bandit across split clips
                ucb_bonus = 0.18 * np.sqrt(math.log(step + 1.0) / (visit_counts + 1.0))
                scores = clip_priors * (np.maximum(0.02, gap_ema) + ucb_bonus)
                probs = scores / np.sum(scores)
                idx = int(rng.choice(n_clips, p=probs))
            else:
                idx = int(rng.integers(0, n_clips))

            wave_1d, text_item, _dur, clip_reward = prepared[idx]
            visit_counts[idx] += 1.0

            # Add subtle random start jitter (+/- 40ms) on longer clips for better small-snippet generalization
            if len(wave_1d) > int(1.5 * target_sr):
                max_shift = int(0.04 * target_sr)
                shift = int(rng.integers(0, max_shift + 1))
                if shift > 0:
                    wave_1d = wave_1d[shift:]

            wave_batch = wave_1d.unsqueeze(0).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            if use_rl:
                loss, raw_mse, step_reward, ref_mse = _paired_rl_flow_step(
                    cfm_model,
                    transformer,
                    wave_batch,
                    text_item,
                    clip_reward=clip_reward,
                    kl_beta=kl_beta,
                    precomputed_text=precomputed_texts[idx],
                )
            else:
                set_lora_scale(transformer, 1.0)
                loss, _, _ = cfm_model(inp=wave_batch, text=[text_item])
                raw_mse = float(loss.detach().cpu().item())
                step_reward = clip_reward
                ref_mse = raw_mse

            if not torch.isfinite(loss):
                if progress_cb is not None:
                    progress_cb(step, steps, last_loss)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            completed_steps += 1
            last_loss = raw_mse
            best_loss = min(best_loss, last_loss)
            rewards_history.append(step_reward)
            ref_losses.append(ref_mse)
            pol_losses.append(raw_mse)

            if use_rl:
                ratio = raw_mse / max(ref_mse, 1e-4)
                gap_ema[idx] = 0.75 * gap_ema[idx] + 0.25 * max(0.02, min(1.5, ratio - 0.55))

            if step % 10 == 0:
                if device.type == "mps" and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if progress_cb is not None:
                progress_cb(step, steps, last_loss)

        elapsed_sec = round(time.monotonic() - t0, 2)
        tail_n = max(1, len(pol_losses) // 3)
        mean_ref_tail = float(np.mean(ref_losses[-tail_n:])) if ref_losses else last_loss
        mean_pol_tail = float(np.mean(pol_losses[-tail_n:])) if pol_losses else last_loss
        ref_improvement_pct = (
            round(((mean_ref_tail - mean_pol_tail) / max(mean_ref_tail, 1e-5)) * 100.0, 2)
            if use_rl and ref_losses
            else 0.0
        )
        mean_reward = round(float(np.mean(rewards_history[-tail_n:])), 4) if rewards_history else 0.0

        meta: dict[str, Any] = {
            "rank": int(rank),
            "alpha": float(alpha),
            "steps": int(completed_steps or steps),
            "learning_rate": float(learning_rate),
            "training_mode": "rl_advantage_flow" if use_rl else "supervised_flow",
            "use_rl": bool(use_rl),
            "kl_beta": float(kl_beta) if use_rl else 0.0,
            "mean_reward": mean_reward,
            "ref_improvement_pct": ref_improvement_pct,
            "avg_clip_quality": round(float(np.mean(clip_priors)), 3),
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
