# Voice Studio

[![Version](https://img.shields.io/badge/version-0.3.1-0A84FF?style=flat-square)](VERSION)
[![CI](https://img.shields.io/github/actions/workflow/status/mr8lu/voice-studio/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/mr8lu/voice-studio/actions/workflows/ci.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/mr8lu/voice-studio/codeql.yml?branch=main&style=flat-square&label=CodeQL)](https://github.com/mr8lu/voice-studio/actions/workflows/codeql.yml)
[![Dependabot](https://img.shields.io/badge/Dependabot-uv%20%2B%20npm-025E8C?style=flat-square&logo=dependabot&logoColor=white)](.github/dependabot.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=flat-square&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon%20(MPS)-000000?style=flat-square&logo=apple&logoColor=white)](#system-support--hardware-calibration)
[![Linux](https://img.shields.io/badge/Linux-CUDA%20%7C%20CPU-FCC624?style=flat-square&logo=linux&logoColor=black)](#system-support--hardware-calibration)
[![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local%20%7C%20Zero%20Cloud-1E8E3E?style=flat-square)](#architecture--engineering-rationale)
[![Accessibility](https://img.shields.io/badge/Accessibility-WCAG%20AA%2FAAA%20(508)-6E56CF?style=flat-square)](#key-capabilities)

**Voice Studio** (`voice-monologue`) is a local-first neural voice cloning, RL-LoRA adaptation, and word-level speech infilling studio powered by [F5-TTS](https://github.com/SWivid/F5-TTS). Capture reusable voice profiles with on-device macOS transcription, partition long recordings into multi-clip training banks, adapt DiT attention weights on Apple Silicon or NVIDIA CUDA, direct multi-part monologues, and repair individual spoken words on a HiDPI waveform. Every model step runs locally with `0 MB` of idle model RAM between sessions.

**[3-Minute Quickstart](docs/QUICKSTART.md)** · **[Workflows & Tutorials](docs/TUTORIALS.md)** · **[Contributing & Release Guide](CONTRIBUTING.md)** · **[Changelog](CHANGELOG.md)**

---

## Key Capabilities

- **Zero-Friction Voice Onboarding (`Capture -> Config -> Train`)**: Record 16-bit PCM WAV directly in the browser or drop iOS Voice Memos (`.m4a`, `.caf`, `.aac`) and standard formats (`.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff`). Recordings at or below your hardware snippet cap remain 100% intact; longer takes automatically split along natural sentence boundaries into a primary reference clip plus a multi-clip training bank while preserving a lossless `*_orig.wav` backup.
- **Native macOS `SpeechAnalyzer` Transcription**: Sub-second on-device transcription and word-level timestamp alignment via a compiled Swift helper (`apple_transcribe.swift`) with zero external ASR cloud calls.
- **RL Advantage-Weighted Flow LoRA (`RL-LoRA`)**: Fine-tunes DiT attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) across every clip on a voice using paired frozen-policy flow evaluation, acoustic + cosine velocity-alignment rewards, UCB1 multi-clip bandit sampling, and KL trust-region regularization (`kl_beta`). Adapters serialize exclusively to pickle-free `safetensors`.
- **Surgical Word & Phrase Infilling (`Enhance Words`)**: Select aligned word chips or brush any time span on the canvas waveform to regenerate a single mispronounced word or phrase in place without altering surrounding prosody.
- **Script Studio & Lossless Mastering**: Direct long-form monologues line-by-line, audition multiple takes per line, and stitch a 24 kHz mono master WAV with configurable breath spacing.
- **Apple HIG Interface & Section 508 Contrast**: High-contrast Light and Dark appearances meeting WCAG AA/AAA contrast ratios, cooperative job cancellation with live elapsed timers, resilient server auto-reconnect, and a collapsible **System Preferences** telemetry drawer.

---

## System Support & Hardware Calibration

### Platform Compatibility Matrix

| Platform | Compute Backend | Audio Ingestion | On-Device Speech-to-Text | Synthesis WAV I/O |
| :--- | :--- | :--- | :--- | :--- |
| **macOS 26+ (Apple Silicon M1 - M5)** | Metal (`mps`) | Native `afconvert` (`ffmpeg` optional) | Native Apple `SpeechAnalyzer` (`swiftc`) | Bundled `libsndfile` (`soundfile`) |
| **macOS 14 - 15 (Apple Silicon)** | Metal (`mps`) | Native `afconvert` (`ffmpeg` optional) | Manual transcript entry | Bundled `libsndfile` (`soundfile`) |
| **Linux (`x86_64` / `aarch64`)** | NVIDIA `cuda` / `cpu` | `ffmpeg` + `soundfile` | Manual transcript entry | Bundled `libsndfile` (`soundfile`) |

> [!IMPORTANT]
> Core WAV synthesis, RL-LoRA training, and word infilling decode and write audio directly through `soundfile` (`libsndfile`) rather than `torchaudio` or `torchcodec`. Voice Studio never requires Homebrew FFmpeg dynamic libraries (`libavutil`) to generate speech.

### Dynamic Hardware Guardrails

F5-TTS Diffusion Transformer self-attention memory scales quadratically with `(reference_duration + target_duration)`. At startup, `hardware_limits.py` probes your OS, chip, accelerator, and unified RAM or discrete VRAM to enforce safe operating bounds automatically:

| Hardware Tier | Detected Memory Profile | Safe Ref Cap | Max Word-Edit Span | Auto-Split Clip Cap | Recommended RL-LoRA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Compact** | `<= 10 GB` Unified RAM or `< 8 GB` VRAM | `12s - 14s` | `22s - 25s` | `10.5s - 11.0s` | Rank `4`, `40 - 50` steps |
| **Standard** | `11 - 20 GB` Unified RAM or `8 - 16 GB` VRAM | `18s - 20s` | `38s - 45s` | `12.5s - 13.5s` | Rank `8`, `60 - 80` steps |
| **Pro** | `21 - 36 GB` Unified RAM | `24s` | `55s` | `15.0s` | Rank `8`, `80` steps |
| **Ultra** | `> 36 GB` Unified RAM or `> 16 GB` VRAM | `30s` | `75s` | `15.0s` | Rank `16`, `100` steps |
| **CPU Fallback** | Host System RAM (`cpu`) | `12s - 15s` | `20s - 28s` | `10.0s - 11.5s` | Rank `4`, `25 - 30` steps |

---

## Quickstart

### Prerequisites

- **Python `3.11+`** managed via **[`uv`](https://docs.astral.sh/uv/)** (`brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **macOS Xcode Command Line Tools** *(macOS only, enables `afconvert` and `swiftc`)*: `xcode-select --install`
- **Node.js `20+` & `npm`** *(required only when building from source)*
- **`ffmpeg`** *(optional on macOS; recommended on Linux for `.mp3` / `.ogg` / `.m4a` upload conversion)*

### Option A: Install Standalone Release Wheel (`uv tool`)

Install the pre-built release wheel (which bundles both the FastAPI engine, native Swift helper source, and compiled React SPA):

```bash
uv tool install https://github.com/mr8lu/voice-studio/releases/latest/download/voice_monologue-0.3.1-py3-none-any.whl
voice-studio
```

Open **http://127.0.0.1:8765** in your browser. When installed as a standalone tool, profiles and takes persist under `~/Library/Application Support/VoiceStudio` on macOS (or `~/.local/share/voice-studio` on Linux).

### Option B: Run from Source

```bash
git clone https://github.com/mr8lu/voice-studio.git
cd voice-studio

# 1. Sync locked Python dependencies into .venv
uv sync

# 2. Install & compile the React 19 + TypeScript studio bundle
npm --prefix frontend ci
npm --prefix frontend run build

# 3. Launch Voice Studio on http://127.0.0.1:8765
uv run voice-studio
```

> [!NOTE]
> On the first macOS transcription call, Voice Studio compiles `apple_transcribe.swift` once via `swiftc -O` and caches the binary by SHA-256 digest under `~/.cache/voice-monologue/bin/`. Model weights (`F5TTS_v1_Base`) download on your first synthesis or training job and unload automatically after 5 minutes of idle time.

---

## Usage Guide

### 1. Create a Voice Profile (`Voices`)
1. Open **Voices** and either drag in an audio file (`.wav`, `.m4a` iOS Voice Memo, `.mp3`, `.flac`) or click **Record Microphone** to read one of the built-in 8 - 10s calibration prompts.
2. On macOS 26+, Apple `SpeechAnalyzer` populates the reference transcript automatically. Review or refine the transcript so punctuation matches your cadence.
3. Choose **Save Voice Only** for immediate zero-shot synthesis, or **Save & Queue LoRA Training** to start background RL-LoRA adaptation right away.

> [!TIP]
> You do not need to pre-trim long Voice Memos. Clips within your hardware snippet cap (`12.5s` on 16 GB Apple Silicon) are kept untouched; longer recordings automatically split at sentence pauses into a primary reference clip plus training snippets on the voice profile.

### 2. Adapt Voice Fidelity with RL-LoRA (`Train / Enhance`)
1. Open **Train / Enhance** on any saved voice card to inspect its reference clip, snippet bank, and optional DSP pre-conditioning (spectral noise gate + 80 Hz high-pass filter).
2. Keep **RL Advantage-Weighted Flow** enabled (`kl_beta = 0.04` default) so updates weight high-reward velocity trajectories across all clips via UCB1 bandit selection while anchoring against base F5-TTS drift.
3. Once queued, monitor live step progress and elapsed seconds in the job pill. Trained adapters hot-swap automatically at synthesis time (`lora_scale` `0.0 - 1.5`).

### 3. Generate Takes & Direct Multi-Line Scripts (`Quick Generate` & `Script Studio`)
- **Single Takes (`Quick Generate`)**: Select a voice, enter target text, tune `Speed` (`0.5x - 2.0x`), `NFE Steps` (`16` draft, `24` balanced, `32+` master), and optional deterministic `Seed`, then click **Generate Take**.
- **Long-Form Monologues (`Script Studio`)**: Break a monologue into individual lines, generate and audition multiple takes per line, lock winners, and click **Stitch Master WAV** to export a seamless 24 kHz WAV with natural breath pauses.

### 4. Repair Individual Words (`Enhance Words`)
1. Click **Enhance Words** on any generated take to inspect its HiDPI waveform and word-aligned transcript chips.
2. Click the word chips that sounded rushed or mispronounced (or drag directly on the waveform) to isolate an edit region.
3. Update the target text if needed and run **Infill Selection**. F5-TTS regenerates only the masked mel frames while preserving the exact waveform before and after your selection.

### 5. Headless CLI & Environment Configuration

Run the web studio with custom network, memory, or storage flags:

```bash
uv run voice-studio --host 127.0.0.1 --port 8765 --idle-unload 300 --data-dir ./my_studio_data
```

Or synthesize a single WAV directly from the terminal without starting the web server:

```bash
uv run voice-monologue "Speak clearly and let the room breathe." --ref-file path/to/reference_24k.wav --ref-text "Exact transcript spoken in the reference clip." --nfe-step 32 --seed 42 -o output.wav
```

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VOICE_STUDIO_DATA_DIR` | `./studio_data` *(source)* or OS App Support *(wheel)* | Root directory for voice profiles, snippets, LoRA weights, takes, and exports |
| `VOICE_STUDIO_IDLE_UNLOAD_SECONDS` | `300` | Seconds of inactivity before F5-TTS weights unload from RAM/VRAM (`0` disables) |
| `VOICE_STUDIO_DEVICE` | `auto` | Compute device override (`mps`, `cuda`, `cpu`, or `auto`) |
| `VOICE_STUDIO_MODEL` | `F5TTS_v1_Base` | Upstream F5-TTS model identifier |
| `VOICE_STUDIO_MAX_REF_SECONDS` | *(hardware-calibrated)* | Explicit override for maximum reference audio duration |

---

## Architecture & Engineering Rationale

- **Pure `soundfile` Synthesis Path (Zero `torchcodec` Fragility)**: Starting in `torchaudio 2.9+`, `torchaudio.load()` delegates to `torchcodec`, which dynamically links against specific Homebrew FFmpeg `libavutil` versions and crashes when FFmpeg is absent or upgraded. `VoiceEngine.synthesize` decodes, resamples, mono-mixes, and RMS-normalizes reference WAVs directly via `soundfile` + PyTorch tensor ops before calling `infer_batch_process`. A static AST test and an unmocked miniature F5-TTS `CFM`/`DiT` E2E test block `torchaudio.load`/`save` and `torchcodec` regressions on every CI run.
- **Pickle-Free Adapter Serialization**: Trained LoRA weights store exclusively as `.safetensors` tensors (`safetensors.torch.save_file` / `load_file`), preventing arbitrary pickle execution when loading adapter files.
- **Lazy Model Lifecycle (`0 MB` Idle Footprint)**: Starting `voice-studio` boots FastAPI in `< 1s` without allocating ~1.5 GB of model weights. A background watchdog releases weights and clears MPS/CUDA caches automatically once idle.
- **Strict Media Privacy Boundary**: `.gitignore` and CI's privacy gate block all audio recordings (`*.wav`, `*.m4a`, `*.mp3`, `*.flac`), model weights (`*.pt`, `*.safetensors`), and `studio_data/` from entering git history or mutation-testing sandboxes.

```text
VERSION                              # Single source of truth for release version (0.3.1)
src/voice_monologue/
  hardware_limits.py                 # OS, Apple Silicon/GPU, and RAM/VRAM safety calibration
  speech_native.py                   # Native SpeechAnalyzer bridge, smart crop & sentence splitter
  native/apple_transcribe.swift      # macOS SpeechAnalyzer / SpeechTranscriber Swift helper
  audio_utils.py                     # Format normalization, NumPy DSP cleanup, peak binning, stitching
  lora.py                            # Hybrid-precision DiT attention LoRA & RL Advantage-Weighted Flow
  engine.py                          # Lazy F5-TTS loader, soundfile synthesis, masked mel infilling
  store.py                           # Atomic local JSON/WAV store with path-traversal protection
  server.py                          # FastAPI REST API, serial JobManager, static SPA router
frontend/src/                        # React 19 + TypeScript + Vite SPA (Apple HIG, WCAG AA/AAA)
scripts/                             # Changelog generator, frontend wheel bundler, AST mutation runner
tests/test_studio.py                 # Unit, API, AST guard, RL-LoRA, and real F5-TTS E2E suite
```

---

## Verification & CI/CD

Run the local verification suite before opening a pull request:

```bash
# 1. Lint Python sources, tests, and build scripts
uv run ruff check src/ tests/ scripts/

# 2. Run unit, security AST guard, and F5-TTS E2E tests
uv run pytest -q

# 3. Typecheck and build the production React bundle (and stage wheel assets)
uv run python scripts/bundle_frontend.py

# 4. Build and verify standalone wheel + sdist packaging
uv build && uv run python scripts/bundle_frontend.py --verify-wheels
```

GitHub-native automation enforces these checks continuously:
- **CI (`.github/workflows/ci.yml`)**: Audits git tree privacy, builds the TypeScript SPA on Node 22, runs Ruff + `pytest` + wheel verification on Apple Silicon (`macos-latest`), and gates pull requests with **GitHub Dependency Review**.
- **SAST & Dependency Patching (`.github/workflows/codeql.yml`, `.github/dependabot.yml`)**: Runs weekly and PR **GitHub CodeQL** (`security-extended`) across Python and TypeScript, paired with native **Dependabot** security and grouped version PRs for `uv`, `npm`, and GitHub Actions.
- **Automated Releases (`.github/workflows/release.yml`)**: Pushing a `v*` tag matching `VERSION` builds the self-contained wheel and source tarball, generates `SHA256SUMS.txt`, extracts release notes from `CHANGELOG.md`, and publishes a GitHub Release.
