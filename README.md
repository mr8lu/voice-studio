# Voice Studio (Local F5-TTS)

A lightweight, privacy-first local voice cloning studio built on [F5-TTS](https://github.com/SWivid/F5-TTS). Capture reusable voice profiles with automatic macOS on-device transcription, train personal LoRA adapters with hardware-aware defaults, synthesize multi-part scripts, and enhance individual words or phrases directly on a waveform - with zero cloud uploads and 0 MB idle model memory.

## Key Features

- **Streamlined Voice Onboarding (`Upload/Record -> Config/Defaults -> Queue Train`)**:
  - Record 16-bit PCM WAV clips in the browser or drag-and-drop iOS Voice Memos (`.m4a`, `.caf`, `.aac`) and standard audio files (`.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff`), auto-normalized to 24 kHz mono WAV via native macOS `afconvert` (or `ffmpeg` fallback).
  - **Native macOS SpeechAnalyzer Auto-Transcription & Multi-Clip Splitting**: Automatically transcribes dropped or recorded voice clips in sub-second time using Apple's on-device `SpeechAnalyzer` / `SpeechTranscriber` Swift bridge. Recordings at or below the safe snippet limit (`<= 12.5s`) stay 100% intact as-is; longer recordings automatically split along natural sentence pauses into a primary reference clip plus multiple clean training snippets attached directly onto the voice (while preserving a backup of the full original recording).
  - **RL Advantage-Weighted Flow LoRA (`RL-LoRA`)**: Trains personal DiT attention adapters across all clips on a voice using paired reference-policy comparison against the frozen base F5-TTS model, acoustic + cosine velocity-alignment reward shaping, UCB1 multi-clip bandit scheduling, EMA baseline advantage weighting, and KL trust-region regularization.
- **Dynamic Hardware & OS Safety Limits**:
  - Automatically detects your OS, Apple Silicon chip / GPU, accelerator (`mps`, `cuda`, `cpu`), and unified RAM or VRAM at runtime (`hardware_limits.py`) to compute safe reference audio limits, word-edit limits, and LoRA step caps - preventing DiT attention memory exhaustion and laptop OOM crashes on long clips.
- **Enhance Words & Phrases (Word-Level Fine-Tuning)**:
  - Tap auto-detected spoken word chips (or drag across the HiDPI canvas waveform) to isolate a single word or phrase, adjust pronunciation or wording, and queue F5-TTS masked speech infilling while leaving surrounding audio untouched. Includes side-by-side revision history.
- **Script Studio & Quick Generate**:
  - Organize multi-part monologues, generate or re-roll individual lines, jump straight into **Enhance Words** for any take, and stitch a master WAV with configurable pauses.
- **Apple HIG Minimalistic UI**:
  - Calm, high-contrast Light and Dark appearances adhering to Apple Human Interface Guidelines and WCAG AA/AAA (Section 508) contrast standards.
- **Strict Media Privacy**:
  - All recordings, voice samples, backups, LoRA weights, generated WAVs, and `studio_data/` are excluded via `.gitignore` so personal voice data is never committed to Git.

## Prerequisites

- **OS**: macOS (Apple Silicon MPS recommended; macOS 26+ enables native `SpeechAnalyzer` auto-transcription via `swiftc`) or Linux
- **Xcode Command Line Tools** (macOS, for `swiftc` and `afconvert`): `xcode-select --install`
- **Python**: 3.11+
- **[uv](https://docs.astral.sh/uv/)**: Python package and virtual environment manager (`brew install uv`)
- **Node.js**: 20+ and `npm` (for building the React/TypeScript frontend)
- **ffmpeg** (optional on macOS; recommended on Linux): Fallback decoder for compressed audio formats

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

> Note: On first use of native Speech-to-Text on macOS, Voice Studio compiles and caches the lightweight Swift helper binary under `~/.cache/voice-monologue/bin/`.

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
| `VOICE_STUDIO_MAX_REF_SECONDS` | *(dynamic)* | Optional override for the hardware-detected max reference clip duration |

### Batch Monologue CLI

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
  __init__.py                  # CLI entrypoints (`voice-studio` and `voice-monologue`)
  audio_utils.py               # WAV/iOS .m4a conversion, NumPy DSP cleanup, cropping, peaks
  hardware_limits.py           # Dynamic OS, RAM/VRAM, and accelerator capability detection
  speech_native.py             # Python bridge + smart 8-12s sentence crop selector
  native/apple_transcribe.swift # Native macOS SpeechAnalyzer / SpeechTranscriber CLI
  lora.py                      # PyTorch attention LoRA injection, training, and hot-swap
  engine.py                    # Lazy-loaded F5-TTS wrapper + dynamic safety limits + infilling
  store.py                     # Local JSON + filesystem store + backups + legacy bootstrap
  server.py                    # FastAPI REST API + serialized job queue + static SPA serving
frontend/
  src/                         # React 19 + TypeScript + Vite SPA (Apple HIG, WCAG AA/AAA)
tests/
  test_studio.py               # Pytest suite covering hardware limits, STT, store, and API
```
