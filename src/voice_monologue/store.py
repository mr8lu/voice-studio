from __future__ import annotations

import json
import os
import platform
import re
import shutil
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .audio_utils import (
    compute_waveform_peaks,
    convert_to_wav,
    enhance_voice_wav,
    inspect_audio,
    merge_snippets_to_wav,
)
from .engine import DEFAULT_REF_FILE, DEFAULT_REF_TEXT, PROJECT_ROOT

DEFAULT_MONOLOGUE_CHUNKS = [
    "Look at the room. Look at the people in it. Nobody wants a coat. They want a feeling.",
    "They want to walk through a door... and have the world decide they belong there before they open their mouth.",
    "You sell them a borrowed past. You call it heritage. You call it quiet.",
    "Then you make it cheap. You cut the cloth thin. You glue the front instead of letting it breathe.",
    "The seam pulls. The cloth drags, heavy and slack, losing what little line it had over time and age.",
    "A man should not be remembered for his clothes. He should be remembered for wearing the right thing.",
    "When the cloth fails, the illusion ends... and you are left standing there in a costume that nobody believes.",
]

RECORDING_PROMPTS = [
    {
        "id": "balanced-neutral",
        "title": "Balanced & Measured (8-10s)",
        "mood": "Neutral",
        "text": (
            "You notice the quiet details first, before anyone speaks. "
            "Then you see where shortcuts weaken the whole thing, "
            "and only what truly holds earns respect."
        ),
    },
    {
        "id": "warm-conversational",
        "title": "Warm & Conversational (8-10s)",
        "mood": "Warm",
        "text": (
            "Honestly, the best work always feels effortless once it is finished. "
            "You take your time, get the rhythm right, and let the room breathe."
        ),
    },
    {
        "id": "crisp-intense",
        "title": "Crisp & Assertive (8-10s)",
        "mood": "Intense",
        "text": (
            "Stop looking at the surface and check the structure underneath. "
            "Every seam tells the truth long after the spotlight moves on."
        ),
    },
]

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _validate_id(value: str) -> str:
    if not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def resolve_default_data_dir(
    *,
    workspace_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve runtime studio_data storage across git checkouts and installed wheels."""
    if workspace_root is not None:
        return workspace_root / "studio_data"

    env_dir = os.environ.get("VOICE_STUDIO_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    if (project_root / "pyproject.toml").is_file():
        return project_root / "studio_data"

    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "VoiceStudio"
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return base / "voice-studio"


class StudioStore:
    """Lightweight JSON + filesystem store for voice clones, takes, and scripts.

    All media lives under `studio_data/` (gitignored) so zero audio enters version control.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        workspace_root: str | Path | None = None,
        bootstrap: bool = True,
    ) -> None:
        explicit_ws = Path(workspace_root) if workspace_root is not None else None
        self.workspace_root = explicit_ws if explicit_ws is not None else PROJECT_ROOT
        self.data_dir = (
            Path(data_dir)
            if data_dir is not None
            else resolve_default_data_dir(workspace_root=explicit_ws)
        )
        self.voices_dir = self.data_dir / "voices"
        self.snippets_dir = self.data_dir / "snippets"
        self.lora_dir = self.data_dir / "lora"
        self.conversions_dir = self.data_dir / "conversions"
        self.takes_dir = self.data_dir / "takes"
        self.exports_dir = self.data_dir / "exports"
        self.db_path = self.data_dir / "library.json"

        self._lock = threading.RLock()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.snippets_dir.mkdir(parents=True, exist_ok=True)
        self.lora_dir.mkdir(parents=True, exist_ok=True)
        self.conversions_dir.mkdir(parents=True, exist_ok=True)
        self.takes_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._conversions_index: dict[str, dict[str, Any]] = {}

        if not self.db_path.exists():
            self._write_state({"voices": [], "takes": [], "projects": []})
            if bootstrap:
                self._bootstrap_existing_workspace()

    @staticmethod
    def _normalize_voice(voice: dict[str, Any]) -> dict[str, Any]:
        voice.setdefault("enhanced", False)
        voice.setdefault("original_audio_filename", None)
        voice.setdefault("snippets", [])
        voice.setdefault("lora_adapter", None)
        return voice

    def _read_state(self) -> dict[str, Any]:
        with self._lock:
            raw = self.db_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            data.setdefault("voices", [])
            data.setdefault("takes", [])
            data.setdefault("projects", [])
            for voice in data["voices"]:
                self._normalize_voice(voice)
            return data

    def _write_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            tmp_path = self.db_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.db_path)

    def _safe_resolve(self, base_dir: Path, filename: str) -> Path:
        base = base_dir.resolve()
        candidate = (base / filename).resolve()
        if candidate.parent != base:
            raise ValueError("Resolved path escapes storage directory.")
        return candidate

    def _bootstrap_existing_workspace(self) -> None:
        """Import existing my_voice.wav as 'Monologue #1' and any existing monologue_part_*.wav takes."""
        ref_candidate = self.workspace_root / DEFAULT_REF_FILE.name
        if not ref_candidate.exists():
            return

        voice = self.create_voice_from_file(
            name="Monologue #1",
            ref_text=DEFAULT_REF_TEXT,
            source_audio_path=ref_candidate,
            description="Original reference recording imported from my_voice.wav.",
            tags=["Monologue", "Default"],
            is_default=True,
        )

        project = self.create_project(
            name="Monologue #1",
            voice_id=voice["id"],
            pause_seconds=0.45,
            chunks=[
                {
                    "text": text,
                    "seed": 42 + idx,
                    "speed": 1.0,
                    "cfg_strength": 2.0,
                    "nfe_step": 32,
                }
                for idx, text in enumerate(DEFAULT_MONOLOGUE_CHUNKS)
            ],
        )

        # Link any already-generated monologue_part_01..07.wav files as Take #1 for each chunk.
        for idx, chunk in enumerate(project["chunks"], start=1):
            part_file = self.workspace_root / f"monologue_part_{idx:02d}.wav"
            if part_file.exists():
                take_id = _new_id("take")
                dst_name = f"{take_id}.wav"
                dst_path = self._safe_resolve(self.takes_dir, dst_name)
                shutil.copy2(part_file, dst_path)
                duration, sr, _ch = inspect_audio(dst_path)
                self.register_take(
                    take_id=take_id,
                    voice_id=voice["id"],
                    text=chunk["text"],
                    audio_filename=dst_name,
                    duration_sec=duration,
                    sample_rate=sr,
                    seed=chunk["seed"],
                    speed=chunk["speed"],
                    cfg_strength=chunk["cfg_strength"],
                    nfe_step=chunk["nfe_step"],
                    project_id=project["id"],
                    chunk_id=chunk["id"],
                    label=f"Part {idx:02d} (Imported)",
                )

    # ---------------------- Voices ---------------------- #

    def list_voices(self) -> list[dict[str, Any]]:
        state = self._read_state()
        return list(state["voices"])

    def get_voice(self, voice_id: str) -> dict[str, Any] | None:
        _validate_id(voice_id)
        for v in self._read_state()["voices"]:
            if v["id"] == voice_id:
                return v
        return None

    def get_voice_audio_path(self, voice_id: str) -> Path:
        voice = self.get_voice(voice_id)
        if not voice:
            raise KeyError(f"Voice not found: {voice_id}")
        path = self._safe_resolve(self.voices_dir, voice["audio_filename"])
        if not path.exists():
            raise FileNotFoundError(f"Audio file missing for voice {voice_id}")
        return path

    def create_voice_from_file(
        self,
        *,
        name: str,
        ref_text: str,
        source_audio_path: str | Path,
        description: str = "",
        tags: list[str] | None = None,
        is_default: bool = False,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Voice name cannot be empty.")
        clean_text = ref_text.strip()
        if not clean_text:
            raise ValueError("Reference transcript cannot be empty.")

        voice_id = _new_id("voice")
        audio_filename = f"{voice_id}.wav"
        dst_path = self._safe_resolve(self.voices_dir, audio_filename)
        duration, sr, _ch = convert_to_wav(source_audio_path, dst_path)

        now = _utc_now()
        clean_tags = [t.strip() for t in (tags or []) if t.strip()]

        with self._lock:
            state = self._read_state()
            make_default = is_default or len(state["voices"]) == 0
            if make_default:
                for existing in state["voices"]:
                    existing["is_default"] = False

            record = self._normalize_voice(
                {
                    "id": voice_id,
                    "name": clean_name,
                    "description": description.strip(),
                    "tags": clean_tags,
                    "ref_text": clean_text,
                    "audio_filename": audio_filename,
                    "duration_sec": duration,
                    "sample_rate": sr,
                    "is_default": make_default,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            state["voices"].append(record)
            self._write_state(state)
            return record

    def update_voice(
        self,
        voice_id: str,
        *,
        name: str | None = None,
        ref_text: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        is_default: bool | None = None,
    ) -> dict[str, Any]:
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            if name is not None:
                clean_name = name.strip()
                if not clean_name:
                    raise ValueError("Voice name cannot be empty.")
                target["name"] = clean_name
            if ref_text is not None:
                clean_text = ref_text.strip()
                if not clean_text:
                    raise ValueError("Reference transcript cannot be empty.")
                target["ref_text"] = clean_text
            if description is not None:
                target["description"] = description.strip()
            if tags is not None:
                target["tags"] = [t.strip() for t in tags if t.strip()]
            if is_default is True:
                for v in state["voices"]:
                    v["is_default"] = v["id"] == voice_id

            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    def _ensure_original_backup_locked(self, voice: dict[str, Any]) -> Path:
        """Create a permanent copy of the voice's original audio before first edit/enhance."""
        if voice.get("original_audio_filename"):
            orig_path = self._safe_resolve(self.voices_dir, voice["original_audio_filename"])
            if orig_path.exists():
                return orig_path
        orig_name = f"{voice['id']}_orig.wav"
        orig_path = self._safe_resolve(self.voices_dir, orig_name)
        cur_path = self._safe_resolve(self.voices_dir, voice["audio_filename"])
        shutil.copy2(cur_path, orig_path)
        voice["original_audio_filename"] = orig_name
        return orig_path

    def get_voice_original_audio_path(self, voice_id: str) -> Path:
        voice = self.get_voice(voice_id)
        if not voice:
            raise KeyError(f"Voice not found: {voice_id}")
        orig_name = voice.get("original_audio_filename")
        if not orig_name:
            raise FileNotFoundError(f"No original audio backup for voice {voice_id}")
        path = self._safe_resolve(self.voices_dir, orig_name)
        if not path.exists():
            raise FileNotFoundError(f"Original audio backup missing for voice {voice_id}")
        return path

    def get_voice_full_source_path(self, voice_id: str) -> Path:
        """Return the uncropped original backup path if present, otherwise the current reference path."""
        voice = self.get_voice(voice_id)
        if not voice:
            raise KeyError(f"Voice not found: {voice_id}")
        orig_name = voice.get("original_audio_filename")
        if orig_name:
            orig_path = self._safe_resolve(self.voices_dir, orig_name)
            if orig_path.exists():
                return orig_path
        cur_path = self._safe_resolve(self.voices_dir, voice["audio_filename"])
        if not cur_path.exists():
            raise FileNotFoundError(f"Voice audio missing for {voice_id}")
        return cur_path

    def split_voice_into_clips(
        self,
        voice_id: str,
        clips: list[dict[str, Any]],
        *,
        apply_dsp: bool = True,
        max_duration_sec: float | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Split a long recording into a primary reference clip plus multiple training snippets.

        Backs up the full original recording losslessly first, writes the highest-clarity
        clip (`is_primary=True`) as the voice's primary reference, and appends all other
        clips onto `voice['snippets']` (deduplicated by normalized transcript).
        """
        _validate_id(voice_id)
        if not clips:
            raise ValueError("No clip windows provided for splitting.")

        max_allowed = float(max_duration_sec if max_duration_sec is not None else self.MAX_SNIPPET_SEC)

        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            orig_path = self._ensure_original_backup_locked(target)
            cur_path = self._safe_resolve(self.voices_dir, target["audio_filename"])
            src_path = orig_path if orig_path.exists() else cur_path

            primary_clip = next((c for c in clips if c.get("is_primary")), clips[0])
            p_start = float(primary_clip["start_sec"])
            p_end = float(primary_clip["end_sec"])
            p_text = str(primary_clip.get("text", "")).strip()

            tmp_primary = self._safe_resolve(self.voices_dir, f"{voice_id}_split_pri_tmp.wav")
            try:
                p_dur, p_sr, _ch = enhance_voice_wav(
                    src_path,
                    tmp_primary,
                    start_sec=p_start,
                    end_sec=p_end,
                    highpass_hz=80.0 if apply_dsp else 0.0,
                    denoise_strength=0.35 if apply_dsp else 0.0,
                    trim_silence=apply_dsp,
                    target_rms=0.09,
                )
                os.replace(tmp_primary, cur_path)
            finally:
                if tmp_primary.exists():
                    tmp_primary.unlink(missing_ok=True)

            target["duration_sec"] = p_dur
            target["sample_rate"] = p_sr
            target["enhanced"] = True
            if p_text:
                target["ref_text"] = p_text

            existing_texts = {
                " ".join(str(s.get("text", "")).lower().split()) for s in target.get("snippets", [])
            }
            if target.get("ref_text"):
                existing_texts.add(" ".join(str(target["ref_text"]).lower().split()))

            created_snippets: list[dict[str, Any]] = []
            for idx, clip in enumerate(clips, start=1):
                if clip is primary_clip:
                    continue
                c_text = str(clip.get("text", "")).strip()
                if not c_text:
                    continue
                norm_text = " ".join(c_text.lower().split())
                if norm_text in existing_texts:
                    continue

                c_start = float(clip["start_sec"])
                c_end = float(clip["end_sec"])
                if c_end - c_start < self.MIN_SNIPPET_SEC:
                    continue

                snippet_id = _new_id("snip")
                filename = f"{voice_id}_{snippet_id}.wav"
                dst_path = self._safe_resolve(self.snippets_dir, filename)
                try:
                    s_dur, s_sr, _ = enhance_voice_wav(
                        src_path,
                        dst_path,
                        start_sec=c_start,
                        end_sec=c_end,
                        highpass_hz=80.0 if apply_dsp else 0.0,
                        denoise_strength=0.25 if apply_dsp else 0.0,
                        trim_silence=False,
                        target_rms=0.09,
                    )
                except ValueError:
                    dst_path.unlink(missing_ok=True)
                    continue

                if s_dur < self.MIN_SNIPPET_SEC or s_dur > max_allowed:
                    dst_path.unlink(missing_ok=True)
                    continue

                snippet = {
                    "id": snippet_id,
                    "label": str(clip.get("label") or f"Part {idx}").strip(),
                    "text": c_text,
                    "audio_filename": filename,
                    "duration_sec": s_dur,
                    "sample_rate": s_sr,
                    "source_format": ".wav",
                    "created_at": _utc_now(),
                }
                target["snippets"].append(snippet)
                created_snippets.append(snippet)
                existing_texts.add(norm_text)

            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target, created_snippets

    def add_voice_snippets_from_slices(
        self,
        voice_id: str,
        *,
        source_audio_path: str | Path,
        clips: list[dict[str, Any]],
        label_prefix: str = "",
        source_format: str = ".wav",
        max_duration_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        """Slice an external over-limit audio file into multiple voice snippets and append all to the voice."""
        _validate_id(voice_id)
        if not clips:
            raise ValueError("No valid speech clips could be extracted from the uploaded audio.")
        max_allowed = float(max_duration_sec if max_duration_sec is not None else self.MAX_SNIPPET_SEC)

        with tempfile.TemporaryDirectory(prefix="voice_snip_split_") as tmp_dir:
            norm_wav = Path(tmp_dir) / "source.wav"
            convert_to_wav(source_audio_path, norm_wav, target_sr=24000)

            with self._lock:
                state = self._read_state()
                target = next((v for v in state["voices"] if v["id"] == voice_id), None)
                if target is None:
                    raise KeyError(f"Voice not found: {voice_id}")

                created: list[dict[str, Any]] = []
                prefix = label_prefix.strip()
                for idx, clip in enumerate(clips, start=1):
                    c_text = str(clip.get("text", "")).strip()
                    if not c_text:
                        continue
                    c_start = float(clip["start_sec"])
                    c_end = float(clip["end_sec"])
                    if c_end - c_start < self.MIN_SNIPPET_SEC:
                        continue

                    snippet_id = _new_id("snip")
                    filename = f"{voice_id}_{snippet_id}.wav"
                    dst_path = self._safe_resolve(self.snippets_dir, filename)
                    try:
                        s_dur, s_sr, _ = enhance_voice_wav(
                            norm_wav,
                            dst_path,
                            start_sec=c_start,
                            end_sec=c_end,
                            highpass_hz=80.0,
                            denoise_strength=0.25,
                            trim_silence=False,
                            target_rms=0.09,
                        )
                    except ValueError:
                        dst_path.unlink(missing_ok=True)
                        continue

                    if s_dur < self.MIN_SNIPPET_SEC or s_dur > max_allowed:
                        dst_path.unlink(missing_ok=True)
                        continue

                    base_label = str(clip.get("label") or f"Part {idx}").strip()
                    full_label = f"{prefix} · {base_label}" if prefix else base_label
                    snippet = {
                        "id": snippet_id,
                        "label": full_label,
                        "text": c_text,
                        "audio_filename": filename,
                        "duration_sec": s_dur,
                        "sample_rate": s_sr,
                        "source_format": source_format.lower(),
                        "created_at": _utc_now(),
                    }
                    target["snippets"].append(snippet)
                    created.append(snippet)

                if not created:
                    raise ValueError("Could not extract any clips within the safe duration bounds.")

                target["updated_at"] = _utc_now()
                self._write_state(state)
                return created

    def enhance_voice_audio(
        self,
        voice_id: str,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
        highpass_hz: float = 80.0,
        denoise_strength: float = 0.35,
        trim_silence: bool = True,
        target_rms: float = 0.09,
        from_original: bool = True,
        new_ref_text: str | None = None,
    ) -> dict[str, Any]:
        """Crop and/or DSP-enhance a voice's reference audio while preserving the original backup."""
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            orig_path = self._ensure_original_backup_locked(target)
            cur_path = self._safe_resolve(self.voices_dir, target["audio_filename"])
            src_path = orig_path if (from_original and orig_path.exists()) else cur_path
            tmp_out = self._safe_resolve(self.voices_dir, f"{voice_id}_enh_tmp.wav")

            try:
                duration, sr, _ch = enhance_voice_wav(
                    src_path,
                    tmp_out,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    highpass_hz=highpass_hz,
                    denoise_strength=denoise_strength,
                    trim_silence=trim_silence,
                    target_rms=target_rms,
                )
                os.replace(tmp_out, cur_path)
            finally:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)

            target["duration_sec"] = duration
            target["sample_rate"] = sr
            target["enhanced"] = True
            if new_ref_text is not None and new_ref_text.strip():
                target["ref_text"] = new_ref_text.strip()
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    def revert_voice_audio(self, voice_id: str) -> dict[str, Any]:
        """Restore the original un-enhanced audio backup for a voice."""
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")
            orig_name = target.get("original_audio_filename")
            if not orig_name:
                raise ValueError("No original recording backup exists for this voice.")
            orig_path = self._safe_resolve(self.voices_dir, orig_name)
            if not orig_path.exists():
                raise FileNotFoundError("Original audio backup file is missing.")

            cur_path = self._safe_resolve(self.voices_dir, target["audio_filename"])
            shutil.copy2(orig_path, cur_path)
            duration, sr, _ch = inspect_audio(cur_path)
            target["duration_sec"] = duration
            target["sample_rate"] = sr
            target["enhanced"] = False
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    # ---------------------- Voice Snippets ---------------------- #

    MIN_SNIPPET_SEC = 1.0
    MAX_SNIPPET_SEC = 12.5

    def add_voice_snippet(
        self,
        voice_id: str,
        *,
        source_audio_path: str | Path,
        text: str,
        label: str = "",
        source_format: str = ".wav",
        max_duration_sec: float | None = None,
    ) -> dict[str, Any]:
        """Add a short training/style snippet (auto-converting .m4a/.caf/etc. to 24 kHz WAV) to a voice."""
        _validate_id(voice_id)
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Snippet transcript cannot be empty.")

        snippet_id = _new_id("snip")
        filename = f"{voice_id}_{snippet_id}.wav"
        dst_path = self._safe_resolve(self.snippets_dir, filename)
        duration, sr, _ch = convert_to_wav(source_audio_path, dst_path, target_sr=24000)

        max_allowed = float(max_duration_sec if max_duration_sec is not None else self.MAX_SNIPPET_SEC)
        if duration < self.MIN_SNIPPET_SEC:
            dst_path.unlink(missing_ok=True)
            raise ValueError(
                f"Snippet is too short ({duration:.2f}s). Keep snippets between 6 and 12 seconds "
                f"(minimum {self.MIN_SNIPPET_SEC:.0f}s)."
            )
        if duration > max_allowed:
            dst_path.unlink(missing_ok=True)
            raise ValueError(
                f"Snippet is too long ({duration:.1f}s). Keep voice snippets <= {max_allowed:.1f}s "
                "(ideal: 6-12s) for clean F5-TTS and LoRA alignment."
            )

        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                dst_path.unlink(missing_ok=True)
                raise KeyError(f"Voice not found: {voice_id}")

            snippet = {
                "id": snippet_id,
                "label": label.strip() or f"Snippet #{len(target['snippets']) + 1}",
                "text": clean_text,
                "audio_filename": filename,
                "duration_sec": duration,
                "sample_rate": sr,
                "source_format": source_format.lower(),
                "created_at": _utc_now(),
            }
            target["snippets"].append(snippet)
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return snippet

    def get_voice_snippet_audio_path(self, voice_id: str, snippet_id: str) -> Path:
        _validate_id(voice_id)
        _validate_id(snippet_id)
        voice = self.get_voice(voice_id)
        if not voice:
            raise KeyError(f"Voice not found: {voice_id}")
        snippet = next((s for s in voice.get("snippets", []) if s["id"] == snippet_id), None)
        if not snippet:
            raise KeyError(f"Snippet not found: {snippet_id}")
        path = self._safe_resolve(self.snippets_dir, snippet["audio_filename"])
        if not path.exists():
            raise FileNotFoundError(f"Snippet audio missing: {snippet_id}")
        return path

    def delete_voice_snippet(self, voice_id: str, snippet_id: str) -> dict[str, Any]:
        _validate_id(voice_id)
        _validate_id(snippet_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")
            snippet = next((s for s in target.get("snippets", []) if s["id"] == snippet_id), None)
            if snippet is None:
                raise KeyError(f"Snippet not found: {snippet_id}")

            path = self._safe_resolve(self.snippets_dir, snippet["audio_filename"])
            path.unlink(missing_ok=True)
            target["snippets"] = [s for s in target["snippets"] if s["id"] != snippet_id]
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    def merge_voice_snippets(
        self,
        voice_id: str,
        snippet_ids: list[str],
        *,
        include_primary: bool = False,
        pause_seconds: float = 0.25,
    ) -> dict[str, Any]:
        """Merge selected short snippets into the voice's primary reference clip + combined transcript."""
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            orig_path = self._ensure_original_backup_locked(target)
            cur_path = self._safe_resolve(self.voices_dir, target["audio_filename"])

            paths: list[Path] = []
            texts: list[str] = []
            if include_primary:
                paths.append(orig_path if orig_path.exists() else cur_path)
                texts.append(target["ref_text"].strip())

            snip_map = {s["id"]: s for s in target.get("snippets", [])}
            for sid in snippet_ids:
                _validate_id(sid)
                snip = snip_map.get(sid)
                if snip is None:
                    raise KeyError(f"Snippet not found: {sid}")
                p = self._safe_resolve(self.snippets_dir, snip["audio_filename"])
                if not p.exists():
                    raise FileNotFoundError(f"Snippet audio missing: {sid}")
                paths.append(p)
                texts.append(snip["text"].strip())

            if not paths:
                raise ValueError("Select at least one snippet to merge into the reference clip.")

            tmp_out = self._safe_resolve(self.voices_dir, f"{voice_id}_merge_tmp.wav")
            try:
                duration, sr, _ch = merge_snippets_to_wav(paths, tmp_out, pause_seconds=pause_seconds)
                os.replace(tmp_out, cur_path)
            finally:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)

            target["duration_sec"] = duration
            target["sample_rate"] = sr
            target["ref_text"] = " ".join(t for t in texts if t)
            target["enhanced"] = True
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    # ---------------------- LoRA Adapters ---------------------- #

    def allocate_lora_path(self, voice_id: str) -> tuple[str, Path]:
        _validate_id(voice_id)
        filename = f"{voice_id}_lora.pt"
        return filename, self._safe_resolve(self.lora_dir, filename)

    def get_voice_lora_path(self, voice_id: str) -> Path | None:
        voice = self.get_voice(voice_id)
        if not voice:
            return None
        adapter = voice.get("lora_adapter")
        if not adapter or not adapter.get("filename"):
            return None
        path = self._safe_resolve(self.lora_dir, adapter["filename"])
        return path if path.exists() else None

    def set_voice_lora(self, voice_id: str, adapter_meta: dict[str, Any]) -> dict[str, Any]:
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            prev = target.get("lora_adapter") or {}
            target["lora_adapter"] = {
                **adapter_meta,
                "enabled": True,
                "scale": float(prev.get("scale", 1.0)),
                "trained_at": _utc_now(),
            }
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    def update_voice_lora(
        self,
        voice_id: str,
        *,
        enabled: bool | None = None,
        scale: float | None = None,
    ) -> dict[str, Any]:
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")
            if not target.get("lora_adapter"):
                raise ValueError("This voice does not have a trained LoRA adapter yet.")
            if enabled is not None:
                target["lora_adapter"]["enabled"] = bool(enabled)
            if scale is not None:
                target["lora_adapter"]["scale"] = round(float(max(0.0, min(scale, 1.5))), 2)
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    def delete_voice_lora(self, voice_id: str) -> dict[str, Any]:
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")
            adapter = target.get("lora_adapter")
            if adapter and adapter.get("filename"):
                path = self._safe_resolve(self.lora_dir, adapter["filename"])
                path.unlink(missing_ok=True)
            target["lora_adapter"] = None
            target["updated_at"] = _utc_now()
            self._write_state(state)
            return target

    # ---------------------- Standalone Audio Converter (.m4a -> .wav) ---------------------- #

    def create_temp_conversion(self, source_path: str | Path, original_name: str) -> dict[str, Any]:
        """Convert an uploaded file (e.g. iOS Voice Memo .m4a) into a clean downloadable 24 kHz WAV."""
        conv_id = _new_id("conv")
        filename = f"{conv_id}.wav"
        dst_path = self._safe_resolve(self.conversions_dir, filename)
        duration, sr, _ch = convert_to_wav(source_path, dst_path, target_sr=24000)
        waveform = compute_waveform_peaks(dst_path, num_bins=180)

        stem = Path(original_name or "recording").stem
        safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("_") or "converted"
        download_name = f"{safe_stem}.wav"

        record = {
            "id": conv_id,
            "original_name": original_name,
            "download_name": download_name,
            "filename": filename,
            "duration_sec": duration,
            "sample_rate": sr,
            "size_bytes": dst_path.stat().st_size,
            "waveform": waveform,
            "created_at": _utc_now(),
        }
        with self._lock:
            self._conversions_index[conv_id] = record
            # Prune oldest temp conversions if more than 25 accumulate
            if len(self._conversions_index) > 25:
                oldest_id = next(iter(self._conversions_index))
                old_rec = self._conversions_index.pop(oldest_id)
                old_path = self._safe_resolve(self.conversions_dir, old_rec["filename"])
                old_path.unlink(missing_ok=True)
        return record

    def get_conversion(self, conv_id: str) -> tuple[Path, dict[str, Any]]:
        _validate_id(conv_id)
        with self._lock:
            rec = self._conversions_index.get(conv_id)
        if not rec:
            raise KeyError(f"Conversion not found or expired: {conv_id}")
        path = self._safe_resolve(self.conversions_dir, rec["filename"])
        if not path.exists():
            raise FileNotFoundError(f"Converted WAV file missing: {conv_id}")
        return path, rec

    def delete_voice(self, voice_id: str) -> None:
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            audio_path = self._safe_resolve(self.voices_dir, target["audio_filename"])
            audio_path.unlink(missing_ok=True)

            if target.get("original_audio_filename"):
                orig_path = self._safe_resolve(self.voices_dir, target["original_audio_filename"])
                orig_path.unlink(missing_ok=True)

            for snip in target.get("snippets", []):
                snip_path = self._safe_resolve(self.snippets_dir, snip["audio_filename"])
                snip_path.unlink(missing_ok=True)

            adapter = target.get("lora_adapter")
            if adapter and adapter.get("filename"):
                lora_path = self._safe_resolve(self.lora_dir, adapter["filename"])
                lora_path.unlink(missing_ok=True)

            state["voices"] = [v for v in state["voices"] if v["id"] != voice_id]
            if target.get("is_default") and state["voices"]:
                state["voices"][0]["is_default"] = True

            self._write_state(state)

    # ---------------------- Takes ---------------------- #

    def list_takes(
        self,
        *,
        voice_id: str | None = None,
        project_id: str | None = None,
    ) -> list[dict[str, Any]]:
        takes = self._read_state()["takes"]
        if voice_id:
            takes = [t for t in takes if t.get("voice_id") == voice_id]
        if project_id:
            takes = [t for t in takes if t.get("project_id") == project_id]
        return list(reversed(takes))

    def get_take(self, take_id: str) -> dict[str, Any] | None:
        _validate_id(take_id)
        for t in self._read_state()["takes"]:
            if t["id"] == take_id:
                return t
        return None

    def get_take_audio_path(self, take_id: str) -> Path:
        take = self.get_take(take_id)
        if not take:
            raise KeyError(f"Take not found: {take_id}")
        path = self._safe_resolve(self.takes_dir, take["audio_filename"])
        if not path.exists():
            raise FileNotFoundError(f"Audio file missing for take {take_id}")
        return path

    def allocate_take_file(self) -> tuple[str, str, Path]:
        take_id = _new_id("take")
        filename = f"{take_id}.wav"
        return take_id, filename, self._safe_resolve(self.takes_dir, filename)

    def register_take(
        self,
        *,
        take_id: str,
        voice_id: str,
        text: str,
        audio_filename: str,
        duration_sec: float,
        sample_rate: int,
        seed: int,
        speed: float = 1.0,
        cfg_strength: float = 2.0,
        nfe_step: int = 24,
        project_id: str | None = None,
        chunk_id: str | None = None,
        source_take_id: str | None = None,
        edit_regions: list[dict[str, Any]] | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        _validate_id(take_id)
        now = _utc_now()
        record = {
            "id": take_id,
            "voice_id": voice_id,
            "project_id": project_id,
            "chunk_id": chunk_id,
            "source_take_id": source_take_id,
            "edit_regions": edit_regions or [],
            "text": text.strip(),
            "audio_filename": audio_filename,
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "seed": seed,
            "speed": speed,
            "cfg_strength": cfg_strength,
            "nfe_step": nfe_step,
            "label": label.strip(),
            "created_at": now,
        }

        with self._lock:
            state = self._read_state()
            state["takes"].append(record)

            if project_id and chunk_id:
                project = next((p for p in state["projects"] if p["id"] == project_id), None)
                if project is not None:
                    chunk = next((c for c in project["chunks"] if c["id"] == chunk_id), None)
                    if chunk is not None:
                        chunk.setdefault("take_ids", [])
                        if take_id not in chunk["take_ids"]:
                            chunk["take_ids"].append(take_id)
                        chunk["active_take_id"] = take_id
                        chunk["text"] = record["text"]
                        project["updated_at"] = now

            self._write_state(state)
            return record

    def delete_take(self, take_id: str) -> None:
        _validate_id(take_id)
        with self._lock:
            state = self._read_state()
            target = next((t for t in state["takes"] if t["id"] == take_id), None)
            if target is None:
                raise KeyError(f"Take not found: {take_id}")

            audio_path = self._safe_resolve(self.takes_dir, target["audio_filename"])
            if audio_path.exists():
                audio_path.unlink()

            state["takes"] = [t for t in state["takes"] if t["id"] != take_id]
            for proj in state["projects"]:
                for chunk in proj["chunks"]:
                    if take_id in chunk.get("take_ids", []):
                        chunk["take_ids"] = [tid for tid in chunk["take_ids"] if tid != take_id]
                    if chunk.get("active_take_id") == take_id:
                        chunk["active_take_id"] = chunk["take_ids"][-1] if chunk["take_ids"] else None

            self._write_state(state)

    # ---------------------- Projects / Scripts ---------------------- #

    def list_projects(self) -> list[dict[str, Any]]:
        return list(self._read_state()["projects"])

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        _validate_id(project_id)
        for p in self._read_state()["projects"]:
            if p["id"] == project_id:
                return p
        return None

    def create_project(
        self,
        *,
        name: str,
        voice_id: str,
        pause_seconds: float = 0.45,
        chunks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Project name cannot be empty.")

        now = _utc_now()
        project_id = _new_id("proj")
        normalized_chunks = []
        for idx, raw in enumerate(chunks or []):
            text = str(raw.get("text", "")).strip()
            if not text:
                continue
            raw_seed = raw.get("seed")
            normalized_chunks.append(
                {
                    "id": _new_id("chunk"),
                    "text": text,
                    "seed": int(raw_seed) if raw_seed is not None else 42 + idx,
                    "speed": float(raw.get("speed", 1.0)),
                    "cfg_strength": float(raw.get("cfg_strength", 2.0)),
                    "nfe_step": int(raw.get("nfe_step", 24)),
                    "active_take_id": None,
                    "take_ids": [],
                }
            )

        project = {
            "id": project_id,
            "name": clean_name,
            "voice_id": voice_id,
            "pause_seconds": float(pause_seconds),
            "chunks": normalized_chunks,
            "stitched_filename": None,
            "stitched_duration_sec": None,
            "created_at": now,
            "updated_at": now,
        }

        with self._lock:
            state = self._read_state()
            state["projects"].append(project)
            self._write_state(state)
            return project

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        voice_id: str | None = None,
        pause_seconds: float | None = None,
    ) -> dict[str, Any]:
        _validate_id(project_id)
        with self._lock:
            state = self._read_state()
            proj = next((p for p in state["projects"] if p["id"] == project_id), None)
            if proj is None:
                raise KeyError(f"Project not found: {project_id}")

            if name is not None:
                clean_name = name.strip()
                if not clean_name:
                    raise ValueError("Project name cannot be empty.")
                proj["name"] = clean_name
            if voice_id is not None:
                proj["voice_id"] = voice_id
            if pause_seconds is not None:
                proj["pause_seconds"] = max(0.0, min(5.0, float(pause_seconds)))

            proj["updated_at"] = _utc_now()
            self._write_state(state)
            return proj

    def add_chunk(
        self,
        project_id: str,
        *,
        text: str,
        seed: int | None = None,
        speed: float = 1.0,
        cfg_strength: float = 2.0,
        nfe_step: int = 24,
    ) -> dict[str, Any]:
        _validate_id(project_id)
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Chunk text cannot be empty.")

        with self._lock:
            state = self._read_state()
            proj = next((p for p in state["projects"] if p["id"] == project_id), None)
            if proj is None:
                raise KeyError(f"Project not found: {project_id}")

            chunk = {
                "id": _new_id("chunk"),
                "text": clean_text,
                "seed": int(seed) if seed is not None else 42 + len(proj["chunks"]),
                "speed": float(speed),
                "cfg_strength": float(cfg_strength),
                "nfe_step": int(nfe_step),
                "active_take_id": None,
                "take_ids": [],
            }
            proj["chunks"].append(chunk)
            proj["updated_at"] = _utc_now()
            self._write_state(state)
            return chunk

    def update_chunk(
        self,
        project_id: str,
        chunk_id: str,
        *,
        text: str | None = None,
        seed: int | None = None,
        speed: float | None = None,
        cfg_strength: float | None = None,
        nfe_step: int | None = None,
        active_take_id: str | None = None,
    ) -> dict[str, Any]:
        _validate_id(project_id)
        _validate_id(chunk_id)
        with self._lock:
            state = self._read_state()
            proj = next((p for p in state["projects"] if p["id"] == project_id), None)
            if proj is None:
                raise KeyError(f"Project not found: {project_id}")
            chunk = next((c for c in proj["chunks"] if c["id"] == chunk_id), None)
            if chunk is None:
                raise KeyError(f"Chunk not found: {chunk_id}")

            if text is not None:
                clean_text = text.strip()
                if not clean_text:
                    raise ValueError("Chunk text cannot be empty.")
                chunk["text"] = clean_text
            if seed is not None:
                chunk["seed"] = int(seed)
            if speed is not None:
                chunk["speed"] = float(speed)
            if cfg_strength is not None:
                chunk["cfg_strength"] = float(cfg_strength)
            if nfe_step is not None:
                chunk["nfe_step"] = int(nfe_step)
            if active_take_id is not None:
                _validate_id(active_take_id)
                if active_take_id not in chunk.get("take_ids", []):
                    # Allow promoting a fine-tuned take derived from a chunk take
                    chunk.setdefault("take_ids", []).append(active_take_id)
                chunk["active_take_id"] = active_take_id

            proj["updated_at"] = _utc_now()
            self._write_state(state)
            return chunk

    def delete_chunk(self, project_id: str, chunk_id: str) -> None:
        _validate_id(project_id)
        _validate_id(chunk_id)
        with self._lock:
            state = self._read_state()
            proj = next((p for p in state["projects"] if p["id"] == project_id), None)
            if proj is None:
                raise KeyError(f"Project not found: {project_id}")
            proj["chunks"] = [c for c in proj["chunks"] if c["id"] != chunk_id]
            proj["updated_at"] = _utc_now()
            self._write_state(state)

    def delete_project(self, project_id: str) -> None:
        _validate_id(project_id)
        with self._lock:
            state = self._read_state()
            proj = next((p for p in state["projects"] if p["id"] == project_id), None)
            if proj is None:
                raise KeyError(f"Project not found: {project_id}")
            if proj.get("stitched_filename"):
                stitched_path = self._safe_resolve(self.exports_dir, proj["stitched_filename"])
                if stitched_path.exists():
                    stitched_path.unlink()
            state["projects"] = [p for p in state["projects"] if p["id"] != project_id]
            self._write_state(state)

    def set_project_stitched(self, project_id: str, filename: str, duration_sec: float) -> dict[str, Any]:
        _validate_id(project_id)
        with self._lock:
            state = self._read_state()
            proj = next((p for p in state["projects"] if p["id"] == project_id), None)
            if proj is None:
                raise KeyError(f"Project not found: {project_id}")
            proj["stitched_filename"] = filename
            proj["stitched_duration_sec"] = duration_sec
            proj["updated_at"] = _utc_now()
            self._write_state(state)
            return proj

    def get_project_stitched_path(self, project_id: str) -> Path:
        proj = self.get_project(project_id)
        if not proj or not proj.get("stitched_filename"):
            raise FileNotFoundError(f"No stitched audio found for project {project_id}")
        path = self._safe_resolve(self.exports_dir, proj["stitched_filename"])
        if not path.exists():
            raise FileNotFoundError(f"Stitched file missing: {path.name}")
        return path
