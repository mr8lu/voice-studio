# Voice Studio (Local F5-TTS)

A lightweight, privacy-first local voice cloning studio built on [F5-TTS](https://github.com/SWivid/F5-TTS). Manage reusable reference voice clones, generate multi-part scripts, and seamlessly fine-tune individual mispronounced words directly on a waveform - with zero cloud uploads and minimal idle RAM/CPU footprint.

## Key Features

- **Local Voice Library**: Record reference clips directly in the browser (zero-dependency 16-bit PCM WAV capture) with guided calibration scripts, or drag-and-drop iOS Voice Memos (`.m4a`, `.caf`, `.aac`) and standard audio files (`.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff`), auto-normalized to 24 kHz mono WAV via native macOS `afconvert` (or `ffmpeg` fallback).
- **Voice Enhancer Drawer (`Enhance` button on any voice)**:
  - **Clean & Crop**: Interactive waveform cropping with a live 6-11s F5-TTS sweet-spot indicator, 1-click pure-NumPy studio DSP cleanup (high-pass rumble filter, STFT spectral denoiser, silence trimming, RMS leveling), automatic original backup, A/B preview, and instant revert.
  - **Multi-Snippet Bank**: Record or drop additional `.m4a`/audio snippets per voice profile and merge selected clips into a richer primary reference WAV + transcript.
  - **Local LoRA Voice Training**: Fine-tune lightweight PyTorch attention LoRA adapters (`to_q`, `to_k`, `to_v`, `to_out.0`, ~1-3 MB) directly on Apple Silicon MPS / CUDA / CPU using your voice's collected snippets. Base F5-TTS weights stay untouched, and trained adapters hot-swap automatically with adjustable strength (`0.0x - 1.5x`) and enable/bypass controls.
- **iOS `.m4a -> .wav` Converter**: Built-in drag-and-drop converter in the Voice Library and Script Studio to turn iPhone Voice Memos into 24 kHz mono WAVs for download or direct import.
- **Interactive Word-Level Fine-Tuner**: Highlight any mispronounced word or phrase on an interactive HiDPI canvas waveform, audition the selection or surrounding context (`+/-0.5s`), tweak spelling or phrasing, and run F5-TTS masked speech infilling so only the highlighted span is re-synthesized while keeping surrounding voice, pacing, and breath intact. Includes A/B revision history.
- **Script Studio**: Organize multi-part monologues and narration scripts, generate or re-roll individual parts, switch voice takes, jump directly into the Word Fine-Tuner for any line, and stitch a master WAV with configurable inter-part pauses.
- **Quick Generate**: Synthesize standalone clips with quality/speed presets (`Fast 16` / `Balanced 24` / `Studio 32` ODE steps).
- **Lightweight Compute & Memory**:
  - Lazy model loading (0 MB model RAM at startup).
  - Automatic idle unload after 5 minutes of inactivity (configurable via `VOICE_STUDIO_IDLE_UNLOAD_SECONDS`) plus a manual **Free Model Memory** button.
  - Serialized single-worker background job queue with zero idle frontend polling.
- **Strict Media Privacy**: All recordings, voice samples, snippets, LoRA weights, generated WAVs, and `studio_data/` are strictly ignored by `.gitignore` so personal voice data is never committed to Git.

## Prerequisites

- **OS**: macOS (Apple Silicon MPS supported; built-in `afconvert` handles iOS `.m4a`/`.caf`/`.aac` out of the box) or Linux
- **Python**: 3.11+
- **[uv](https://docs.astral.sh/uv/)**: Python package and virtual environment manager (`brew install uv`)
- **Node.js**: 20+ and `npm` (for building the React/TypeScript frontend)
- **ffmpeg** (optional on macOS; recommended on Linux): Fallback decoder for compressed formats like `.m4a`, `.mp3`, or `.webm`

## Quick Start

### 1. Install Backend Dependencies

```bash
uv sync
```

### 2. Build the Frontend UI

```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Launch Voice Studio

```bash
uv run voice-studio
```

Open **http://127.0.0.1:8765** in your browser.

> On first launch, if `my_voice.wav` and `output/part_*.wav` exist in the repository root, Voice Studio automatically bootstraps them into `studio_data/` as your **Monologue #1** voice profile and script project without touching the original files.

## CLI Options & Environment Variables

```bash
# Custom host/port or idle auto-unload timeout (in seconds, 0 disables auto-unload)
uv run voice-studio --host 127.0.0.1 --port 8765 --idle-unload 300
```

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `VOICE_STUDIO_DATA_DIR` | `./studio_data` | Local directory for voice library, takes, projects, and metadata JSON |
| `VOICE_STUDIO_IDLE_UNLOAD_SECONDS` | `300` | Automatically unload F5-TTS weights from RAM/VRAM after idle period |
| `VOICE_STUDIO_DEVICE` | `auto` | Force `mps`, `cuda`, `cpu`, or leave `auto` |
| `VOICE_STUDIO_MODEL` | `F5TTS_v1_Base` | F5-TTS checkpoint identifier |

### Batch Monologue CLI

The original chunked synthesis CLI is also available:

```bash
uv run voice-monologue
```

## Development

### Backend + Hot-Reload Frontend

Run the FastAPI backend in one terminal:

```bash
uv run voice-studio --reload
```

Run the Vite dev server (proxies `/api` to `127.0.0.1:8765`) in another terminal:

```bash
cd frontend
npm run dev
```

### Running Tests & Checks

```bash
# Backend unit & API tests
uv run pytest

# Backend lint
uv run ruff check src tests

# Frontend type-check & production build
cd frontend && npm run build
```

## Repository Structure

```text
src/voice_monologue/
  __init__.py      # CLI entrypoints (`voice-studio` and `voice-monologue`)
  audio_utils.py   # WAV/iOS .m4a conversion, NumPy DSP cleanup, cropping, merging, peaks
  lora.py          # Zero-dependency PyTorch attention LoRA injection, training, and hot-swap
  engine.py        # Lazy-loaded F5-TTS wrapper + LoRA adapters + word-level speech infilling
  store.py         # Local JSON + filesystem store + backups + snippets + legacy bootstrap
  server.py        # FastAPI REST API + serialized job queue + static SPA serving
generate_monologue.py # Original standalone chunked monologue synthesis script
frontend/
  src/             # React 19 + TypeScript + Vite SPA (Apple HIG styling, WCAG AA/AAA)
tests/
  test_studio.py   # Pytest suite covering store, audio utilities, API, and word editing
```
