# Voice Studio (`voice-monologue`)

A privacy-first, local neural voice cloning and speech editing studio powered by [F5-TTS](https://github.com/SWivid/F5-TTS). Capture reusable voice profiles with sub-second on-device macOS transcription, auto-partition long recordings into multi-clip training banks, fine-tune personal RL-LoRA attention adapters on Apple Silicon or CUDA, direct multi-part scripts, and repair individual spoken words on a HiDPI waveform - with zero cloud uploads and `0 MB` idle model RAM.

- **Quickstart (3 min setup)**: [`docs/QUICKSTART.md`](docs/QUICKSTART.md)
- **Step-by-Step Tutorials**: [`docs/TUTORIALS.md`](docs/TUTORIALS.md)
- **Contributing & Release Workflow**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Release History**: [`CHANGELOG.md`](CHANGELOG.md) (governed by [`VERSION`](VERSION))

---

## Highlights

- **Streamlined Voice Onboarding (`Capture -> Config -> Train`)**:
  - Record 16-bit PCM WAV directly in the browser or drop iOS Voice Memos (`.m4a`, `.caf`, `.aac`) and standard audio formats (`.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff`), normalized automatically to 24 kHz mono WAV via native macOS `afconvert` (or `ffmpeg` fallback).
  - **Native macOS `SpeechAnalyzer` Auto-Transcription & Multi-Clip Splitting**: Sub-limit clips (`<= 12.5s`) stay 100% intact as-is. Longer recordings automatically split along natural sentence boundaries into a primary reference clip plus clean training snippets on the voice profile, keeping a lossless `*_orig.wav` backup.
- **RL Advantage-Weighted Flow LoRA (`RL-LoRA`)**:
  - Adapts DiT attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) across every clip on a voice using paired reference-policy evaluation against frozen base F5-TTS, acoustic + cosine velocity-alignment rewards, UCB1 multi-clip bandit sampling, and KL trust-region regularization.
  - Accelerated on Apple Silicon (`mps`) and NVIDIA (`cuda`) via hybrid `float32` master LoRA parameters + `bfloat16` autocast and precomputed text token tensors (~2.5 - 3.5 min for 60 steps on M-series 16 GB).
- **Dynamic Hardware & OS Guardrails**:
  - Detects your OS, chip, accelerator (`mps`, `cuda`, `cpu`), and unified RAM / VRAM at runtime (`hardware_limits.py`) to calibrate safe reference caps, word-edit limits, and LoRA step bounds automatically.
- **Surgical Word & Phrase Infilling (`Enhance Words`)**:
  - Tap spoken word chips aligned by Apple `SpeechAnalyzer` (or drag across the canvas waveform) to re-synthesize a single word or phrase in place while leaving surrounding audio untouched.
- **Script Studio & Lossless Mastering**:
  - Direct multi-part monologues line-by-line, audition multiple takes per line, and stitch a master 24 kHz WAV with configurable breath pauses.
- **Apple HIG Minimalistic Interface & Collapsible System Preferences**:
  - High-contrast **Light** and **Dark** appearances meeting WCAG AA/AAA (Section 508) standards, resilient auto-reconnect on server restarts, live job elapsed timers with cooperative cancellation, and a collapsible **System Preferences** (`Verbose` telemetry + release version `v0.3.0`) sidebar drawer.
- **Zero Voice Leakage by Design**:
  - Personal recordings (`my_voice.wav`, `*.wav`, `*.m4a`), LoRA weights (`*.pt`), and `studio_data/` are gitignored and excluded from all test and mutation sandboxes.

---

## Prerequisites

| Requirement | Details |
| :--- | :--- |
| **OS** | macOS (Apple Silicon `mps` recommended; macOS 26+ enables native `SpeechAnalyzer` STT) or Linux (`cuda` / `cpu`) |
| **Xcode Command Line Tools** | macOS only, for `swiftc` and `afconvert`: `xcode-select --install` |
| **Python** | `3.11+` |
| **[`uv`](https://docs.astral.sh/uv/)** | Required Python environment and package manager (`brew install uv`) |
| **Node.js & `npm`** | `20+` (for building the React 19 + TypeScript frontend bundle) |
| **`ffmpeg`** | Optional on macOS; recommended on Linux (`brew install ffmpeg` / `apt install ffmpeg`) |

---

## Quick Start

```bash
# 1. Install locked Python dependencies into .venv
uv sync

# 2. Install & build the production frontend bundle
npm --prefix frontend install
npm --prefix frontend run build

# 3. Launch Voice Studio
uv run voice-studio
```

Open **http://127.0.0.1:8765** in your browser.

> First-time macOS note: On the first transcription call, Voice Studio compiles and caches the lightweight `apple_transcribe` Swift binary under `~/.cache/voice-monologue/bin/`.

For a guided walkthrough of your first voice clone, multi-clip RL-LoRA adapter, Script Studio project, and word-level edit, read:
- **[Quickstart Guide (`docs/QUICKSTART.md`)](docs/QUICKSTART.md)**
- **[Tutorials & Studio Workflows (`docs/TUTORIALS.md`)](docs/TUTORIALS.md)**

---

## CLI Reference & Environment Configuration

```bash
# Launch web studio on custom host/port or customize idle model unload timeout (0 disables)
uv run voice-studio --host 127.0.0.1 --port 8765 --idle-unload 300

# Check release version (sourced from root VERSION file)
uv run voice-studio --version

# Direct single-clip CLI synthesis
uv run voice-monologue "Speak clearly and let the room breathe." 
  --ref-file path/to/ref.wav 
  --ref-text "Exact transcript of the reference clip." 
  --nfe-step 32 
  -o output.wav
```

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `VOICE_STUDIO_DATA_DIR` | `./studio_data` | Directory for local voice profiles, snippets, LoRA adapters, takes, and projects |
| `VOICE_STUDIO_IDLE_UNLOAD_SECONDS` | `300` | Unload F5-TTS weights from RAM/VRAM after idle period (`0` keeps loaded) |
| `VOICE_STUDIO_DEVICE` | `auto` | Force `mps`, `cuda`, `cpu`, or leave `auto` |
| `VOICE_STUDIO_MODEL` | `F5TTS_v1_Base` | F5-TTS model checkpoint name |
| `VOICE_STUDIO_MAX_REF_SECONDS` | *(dynamic)* | Override hardware-calibrated maximum reference clip duration |

---

## Verification, Linting & Mutation Testing

```bash
# Python lint check
uv run ruff check src/ tests/ scripts/

# Unit & FastAPI integration suite
uv run pytest -q

# Frontend TypeScript check & production build
npm --prefix frontend run build

# Isolated AST mutation testing (runs in an ephemeral temp sandbox with zero audio files)
uv run python scripts/run_mutation_tests.py

# Regenerate CHANGELOG.md from VERSION + git commit log
uv run python scripts/generate_changelog.py
```

---

## Repository Layout

```text
VERSION                              # Canonical release version (e.g. 0.3.0)
CHANGELOG.md                         # Auto-generated release history (via scripts/generate_changelog.py)
CONTRIBUTING.md                      # Architecture, privacy rules, mutation tests, release guide
docs/
  QUICKSTART.md                      # End-to-end 3-minute installation & first-take walkthrough
  TUTORIALS.md                       # Multi-clip splitting, RL-LoRA, Script Studio, Word Fine-Tuner
scripts/
  generate_changelog.py              # Deterministic CHANGELOG.md builder
  run_mutation_tests.py              # Ephemeral-sandbox AST mutation test runner
src/voice_monologue/
  __init__.py                        # Package version export & CLI entrypoints
  audio_utils.py                     # Format conversion, NumPy DSP cleanup, cropping, stitching
  hardware_limits.py                 # Dynamic OS, chip, RAM/VRAM, and safety limit calibration
  speech_native.py                   # Native SpeechAnalyzer bridge, smart crop & sentence splitter
  native/apple_transcribe.swift      # macOS SpeechAnalyzer / SpeechTranscriber Swift helper
  lora.py                            # Hybrid-precision attention LoRA & RL Advantage-Weighted Flow
  engine.py                          # Lazy F5-TTS lifecycle, duration guardrails, speech infilling
  store.py                           # Atomic local JSON/WAV store under gitignored studio_data/
  server.py                          # FastAPI REST API, prioritized JobManager, static SPA host
frontend/
  src/                               # React 19 + TypeScript + Vite SPA (Apple HIG, WCAG AA/AAA)
tests/
  test_studio.py                     # Unit, API, RL-LoRA, job queue, and version-sync test suite
```
