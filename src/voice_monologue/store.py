from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .audio_utils import convert_to_wav, inspect_audio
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
        self.workspace_root = Path(workspace_root) if workspace_root is not None else PROJECT_ROOT
        self.data_dir = Path(data_dir) if data_dir is not None else (self.workspace_root / "studio_data")
        self.voices_dir = self.data_dir / "voices"
        self.takes_dir = self.data_dir / "takes"
        self.exports_dir = self.data_dir / "exports"
        self.db_path = self.data_dir / "library.json"

        self._lock = threading.RLock()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.takes_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        if not self.db_path.exists():
            self._write_state({"voices": [], "takes": [], "projects": []})
            if bootstrap:
                self._bootstrap_existing_workspace()

    def _read_state(self) -> dict[str, Any]:
        with self._lock:
            raw = self.db_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            data.setdefault("voices", [])
            data.setdefault("takes", [])
            data.setdefault("projects", [])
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

            record = {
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

    def delete_voice(self, voice_id: str) -> None:
        _validate_id(voice_id)
        with self._lock:
            state = self._read_state()
            target = next((v for v in state["voices"] if v["id"] == voice_id), None)
            if target is None:
                raise KeyError(f"Voice not found: {voice_id}")

            audio_path = self._safe_resolve(self.voices_dir, target["audio_filename"])
            if audio_path.exists():
                audio_path.unlink()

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
