# Quickstart Guide

Get Voice Studio running locally in under three minutes. Everything executes on your machine - zero cloud accounts, zero telemetry, and zero idle model memory when you step away.

---

## 1. Prerequisites

Check these tools before cloning:

- **Operating System**:
  - **macOS (Apple Silicon M1 - M5 recommended)**: Unlocks Metal (`mps`) acceleration, native `afconvert` audio normalization, and sub-second on-device transcription via Apple `SpeechAnalyzer` (macOS 26+).
  - **Linux (CUDA or CPU)**: Supported via PyTorch CUDA/CPU backends and `ffmpeg`.
- **Xcode Command Line Tools (macOS only)**:
  ```bash
  xcode-select --install
  ```
- **Python 3.11+ & `uv`**:
  Voice Studio uses [`uv`](https://docs.astral.sh/uv/) exclusively for virtual environments and dependency locking.
  ```bash
  brew install uv
  ```
- **Node.js 20+ & `npm`**:
  Required once to build the React + TypeScript studio interface.
  ```bash
  node --version   # v20.0.0 or newer
  ```
- **`ffmpeg` (optional on macOS, recommended on Linux)**:
  Fallback decoder for compressed uploads (`.mp3`, `.ogg`, `.opus`, `.m4a` on non-macOS hosts).
  ```bash
  brew install ffmpeg
  ```

---

## 2. Install & Build

Clone the repository, sync the Python environment, and compile the static UI bundle:

```bash
git clone git@github.com:mr8lu/voice-monologue.git
cd voice-monologue

# 1. Provision .venv and install locked Python dependencies
uv sync

# 2. Build the production frontend bundle
npm --prefix frontend install
npm --prefix frontend run build
```

Verify your installed release version:

```bash
uv run voice-studio --version
```

---

## 3. Launch Voice Studio

Start the local server:

```bash
uv run voice-studio
```

Open **http://127.0.0.1:8765** in Safari, Chrome, or Arc.

Notice that startup completes in under a second. F5-TTS weights stay unloaded (`0 MB model RAM until needed`) until you actually submit a synthesis, word-edit, or LoRA training job, and unload automatically after 5 minutes of inactivity.

---

## 4. Create Your First Voice & Take (60 Seconds)

1. **Capture a Voice (`Voices` tab)**:
   - Drag in a voice recording (`.wav`, `.m4a` iOS Voice Memo, `.mp3`, `.flac`) or click **Record Microphone** and read one of the built-in 8 - 10s prompts.
   - On macOS 26+, Apple `SpeechAnalyzer` automatically fills in the reference transcript.
   - Short clips (`<= 12.5s`) remain untouched as-is. Longer recordings automatically partition along sentence pauses into a primary clip plus attached training snippets.
2. **Save (or Save & Queue RL-LoRA Training)**:
   - Click **Save Voice Only** for instant zero-shot cloning, or click **Save & Queue LoRA Training** to adapt DiT attention weights across every clip on that voice.
3. **Synthesize Speech (`Quick Generate` tab)**:
   - Pick your voice profile, enter a line of dialogue, and click **Generate Take**.
4. **Polish Any Word (`Enhance Words` tab)**:
   - Click **Enhance Words** on any generated take, tap the spoken word chips you want to fix, edit the phrase, and render a surgical speech infill without re-rolling the rest of the sentence.

---

## 5. System Preferences & Memory Control

Click **System Preferences** (`v0.3.0`) at the bottom-left of the sidebar at any time to toggle:
- **Appearance**: High-contrast **Light** and **Dark** themes (Section 508 / WCAG AA-AAA compliant).
- **Verbose Telemetry**: Detected chip, unified RAM / VRAM tier, hardware-calibrated reference and edit duration caps, Apple `SpeechAnalyzer` readiness, and a one-click **Release Memory** button to free F5-TTS weights immediately.

Next up: explore [Tutorials & Workflows](./TUTORIALS.md) for deep dives into multi-clip RL-LoRA fine-tuning, multi-part Script Studio mastering, and word-level infilling.
