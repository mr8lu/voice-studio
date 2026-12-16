# Contributing to Voice Studio

Contributions that improve audio fidelity, Apple Silicon / CUDA efficiency, accessibility, and test rigor are welcome. This guide covers environment setup, architectural conventions, privacy guardrails, mutation testing, and the release workflow.

---

## Strict Voice & Media Privacy Rule

**Never commit personal voice recordings, generated takes, or trained adapter checkpoints.**

- `.gitignore` blocks `*.wav`, `*.mp3`, `*.m4a`, `*.caf`, `*.aac`, `*.flac`, `*.ogg`, `*.opus`, `*.aiff`, `*.pt`, `*.safetensors`, and `studio_data/`.
- All automated unit tests, API integration tests, and mutation tests **must** synthesize ephemeral sine/chirp waveforms in memory (`tmp_path` / `io.BytesIO`) and must never read or depend on `my_voice.wav` or `studio_data/`.
- Before opening a pull request, verify zero media files are staged:
  ```bash
  git status -s
  ```

---

## Development Environment Setup

### Prerequisites
- Python 3.11+ managed exclusively via [`uv`](https://docs.astral.sh/uv/) (do not use raw `pip` or `venv`).
- Node.js 20+ and `npm`.
- macOS Xcode Command Line Tools (`xcode-select --install`) when working on `native/apple_transcribe.swift` or `afconvert` pipelines.

### Install & Run in Dev Mode

```bash
# Sync runtime + dev dependencies (pytest, ruff, httpx)
uv sync

# Install frontend packages
npm --prefix frontend install
```

Run the backend and Vite hot-reload frontend in separate terminals:

```bash
# Terminal 1 - FastAPI server on http://127.0.0.1:8765
uv run voice-studio

# Terminal 2 - Vite dev server on http://127.0.0.1:5173 (proxies /api -> :8765)
npm --prefix frontend run dev
```

---

## Architecture Overview

| Module / Directory | Responsibility |
| :--- | :--- |
| `VERSION` | Single source of truth for the release version across Python, FastAPI `/api/health`, CLI `--version`, and the Vite UI build |
| `src/voice_monologue/hardware_limits.py` | Runtime detection of OS, Apple Silicon / GPU model, RAM/VRAM tier, and dynamic reference/edit/LoRA safety bounds |
| `src/voice_monologue/speech_native.py` | Python wrapper for `native/apple_transcribe.swift`, smart 8 - 12s crop recommendation, and sentence-aligned multi-clip partitioning |
| `src/voice_monologue/audio_utils.py` | Multi-format ingestion (`afconvert` / `ffmpeg` -> 24 kHz mono WAV), spectral gate denoise, high-pass EQ, waveform peak binning, and lossless stitching |
| `src/voice_monologue/lora.py` | Attention `LoRALinear` wrapper (`float32` master weights + `bfloat16` autocast), RL Advantage-Weighted Flow trainer, UCB1 clip bandit, and checkpoint hot-swapping |
| `src/voice_monologue/engine.py` | Thread-safe lazy F5-TTS loader, idle memory watchdog, duration guardrails, synthesis, and masked word-level mel infilling |
| `src/voice_monologue/store.py` | Atomic JSON + filesystem persistence under `studio_data/` with path-traversal validation and lossless `*_orig.wav` backups |
| `src/voice_monologue/server.py` | FastAPI REST endpoints, prioritized background `JobManager` with live elapsed timers and cooperative cancellation, and static SPA hosting |
| `frontend/src/` | React 19 + TypeScript studio following Apple Human Interface Guidelines and WCAG AA/AAA (Section 508) contrast ratios |
| `scripts/generate_changelog.py` | Deterministic `CHANGELOG.md` generator from `VERSION` and Git history |
| `scripts/run_mutation_tests.py` | Isolated temp-sandbox AST mutation testing runner (strictly excludes all `.wav` and `studio_data/` files) |

---

## Design & Coding Standards

1. **UI & Accessibility**:
   - Follow Apple Human Interface Guidelines: calm visual hierarchy, progressive disclosure for advanced DSP/LoRA knobs, and persisted user preferences (such as Light/Dark appearance and the collapsible **System Preferences** panel).
   - Maintain WCAG AA/AAA (Section 508) contrast across both Light and Dark themes, visible `:focus-visible` outlines, and explicit ARIA attributes (`aria-expanded`, `aria-controls`, `aria-live`).
2. **Typography**:
   - Use plain hyphens/dashes (`-`) in documentation, UI copy, and comments rather than em dashes.
3. **Type Safety & Linting**:
   - Python code must pass `uv run ruff check src/ tests/ scripts/` with zero warnings.
   - TypeScript code must pass `npm --prefix frontend run build` (`tsc -b && vite build`) under `strict: true` without casts that bypass type checking.

---

## Verification & Mutation Testing

Run the full quality gate before committing:

```bash
# 1. Lint Python sources, tests, and scripts
uv run ruff check src/ tests/ scripts/

# 2. Run unit & API integration tests
uv run pytest -q

# 3. Type-check and build production frontend assets
npm --prefix frontend run build

# 4. Run isolated AST mutation testing (zero personal audio files included)
uv run python scripts/run_mutation_tests.py
```

### How Mutation Testing Works
`scripts/run_mutation_tests.py` copies only tracked Python code (`src/`, `tests/`, `pyproject.toml`, `VERSION`) into an ephemeral `tempfile.TemporaryDirectory()`, verifies that **zero** `.wav` / `.m4a` / `.pt` / `studio_data` files exist in the sandbox, injects targeted AST mutations (boundary comparisons, duration limits, RL-LoRA numerical invariants, path validation, clip partitioning), and asserts that `pytest` kills the mutants without touching your live working tree or any running server.

---

## Release & Versioning Checklist

1. Update the version string in the root `VERSION` file (for example `0.3.1` -> `0.4.0`), `pyproject.toml`, `frontend/package.json`, and the version badge in `README.md`.
   - `tests/test_studio.py` enforces that `VERSION`, `pyproject.toml`, `frontend/package.json`, `README.md`, `voice_monologue.__version__`, and `GET /api/health` stay in lockstep.
2. Build and stage the production frontend bundle so `__APP_VERSION__` and packaged wheel assets embed the new version:
   ```bash
   uv run python scripts/bundle_frontend.py
   ```
3. Regenerate `CHANGELOG.md` automatically (never hand-edit `CHANGELOG.md`):
   ```bash
   uv run python scripts/generate_changelog.py
   ```
4. Verify lint, tests, and standalone wheel contents, then commit and tag to trigger `.github/workflows/release.yml`:
   ```bash
   uv run ruff check src/ tests/ scripts/
   uv run pytest -q
   uv build && uv run python scripts/bundle_frontend.py --verify-wheels
   git add VERSION pyproject.toml frontend/package.json README.md CHANGELOG.md
   git commit -m "chore(release): bump version to v0.4.0"
   git tag v0.4.0
   git push origin main --tags
   ```

---

## GitHub-Native CI/CD & Security Settings

- **`.github/workflows/ci.yml`**: Runs on pushes and pull requests to `main` (including Dependabot PRs) to enforce zero tracked audio/checkpoint files, TypeScript + Vite SPA compilation, `macos-latest` Ruff + `pytest` E2E verification, wheel asset verification, and `actions/dependency-review-action@v4`.
- **`.github/workflows/codeql.yml`**: Runs GitHub CodeQL (`security-extended`) for `python` and `javascript-typescript` on every push, PR, and weekly schedule.
- **`.github/dependabot.yml`**: Monitors `uv` (`pyproject.toml` / `uv.lock`), `npm` (`frontend/`), and `github-actions` ecosystems for security advisories and weekly grouped minor/patch updates.
- **Repository Settings Prerequisite**: In GitHub `Settings -> Code security`, ensure **Dependency graph**, **Dependabot alerts**, and **Dependabot security updates** are enabled.
