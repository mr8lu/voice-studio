from __future__ import annotations

import argparse
from pathlib import Path

from voice_monologue import DEFAULT_REF_FILE, DEFAULT_REF_TEXT, VoiceModel
from voice_monologue.store import DEFAULT_MONOLOGUE_CHUNKS

CHUNKS = DEFAULT_MONOLOGUE_CHUNKS


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or stitch monologue parts with F5-TTS.")
    parser.add_argument(
        "--parts",
        type=int,
        nargs="+",
        default=None,
        help="Generate only specific 1-based part numbers (e.g., --parts 7 or --parts 3 7).",
    )
    parser.add_argument(
        "--stitch-only",
        action="store_true",
        help="Skip synthesis and stitch existing monologue_part_*.wav files into monologue_full.wav.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base seed (default: 42).")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier (default: 1.0).")
    parser.add_argument("--nfe-step", type=int, default=32, help="Diffusion steps (default: 32).")
    parser.add_argument("--pause", type=float, default=0.45, help="Pause between stitched parts in seconds.")
    args = parser.parse_args()

    model = VoiceModel(
        ref_file=DEFAULT_REF_FILE,
        ref_text=DEFAULT_REF_TEXT,
    )
    outputs = model.generate_monologue(
        CHUNKS,
        output_dir=Path(__file__).resolve().parent,
        prefix="monologue_part",
        combined_filename="monologue_full.wav",
        pause_seconds=args.pause,
        seed=args.seed,
        speed=args.speed,
        nfe_step=args.nfe_step,
        parts=set(args.parts) if args.parts else None,
        stitch_only=args.stitch_only,
    )
    print("\nGenerated files:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
