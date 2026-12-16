from __future__ import annotations

import argparse

from .engine import (
    DEFAULT_REF_FILE,
    DEFAULT_REF_TEXT,
    VERSION_FILE,
    EditRegion,
    VoiceEngine,
    VoiceModel,
    get_version,
)
from .server import create_app, run_studio
from .store import StudioStore

__version__ = get_version()

__all__ = [
    "DEFAULT_REF_FILE",
    "DEFAULT_REF_TEXT",
    "VERSION_FILE",
    "EditRegion",
    "StudioStore",
    "VoiceEngine",
    "VoiceModel",
    "__version__",
    "create_app",
    "get_version",
    "main",
    "studio_main",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate speech using the cloned F5-TTS voice model.")
    parser.add_argument("-V", "--version", action="version", version=f"voice-monologue {get_version()}")
    parser.add_argument("text", help="Text to synthesize.")
    parser.add_argument("-o", "--output", default="output.wav", help="Output WAV file path.")
    parser.add_argument("--ref-file", default=str(DEFAULT_REF_FILE), help="Reference voice WAV path.")
    parser.add_argument("--ref-text", default=DEFAULT_REF_TEXT, help="Exact transcript of the reference clip.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation.")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier.")
    parser.add_argument("--nfe-step", type=int, default=24, help="Diffusion steps (16 fast, 24 balanced, 32 quality).")
    parser.add_argument("--device", default=None, help="Torch device override (e.g. mps, cpu).")
    args = parser.parse_args()

    model = VoiceModel(ref_file=args.ref_file, ref_text=args.ref_text, device=args.device)
    wav, sr, _ = model.infer(
        args.text,
        seed=args.seed,
        speed=args.speed,
        nfe_step=args.nfe_step,
        file_wave=args.output,
    )
    print(f"Wrote {args.output} ({len(wav) / sr:.2f}s @ {sr} Hz)")


def studio_main() -> None:
    parser = argparse.ArgumentParser(description="Launch the local-first Voice Studio web app.")
    parser.add_argument("-V", "--version", action="version", version=f"voice-studio {get_version()}")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--idle-unload",
        type=float,
        default=300.0,
        help="Automatically unload F5-TTS weights after N idle seconds (0 to disable). Default: 300s.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Custom storage directory for voice profiles, takes, and LoRA adapters.",
    )
    args = parser.parse_args()
    print(f"Starting Voice Studio at http://{args.host}:{args.port} (lazy model loading enabled)")
    run_studio(host=args.host, port=args.port, idle_timeout=args.idle_unload, data_dir=args.data_dir)
