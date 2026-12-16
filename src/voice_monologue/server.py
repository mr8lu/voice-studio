from __future__ import annotations

import logging
import queue
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audio_utils import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    compute_waveform_peaks,
    convert_to_wav,
    inspect_audio,
    stitch_wav_files,
)
from .engine import (
    PROJECT_ROOT,
    EditRegion,
    VoiceEngine,
    get_version,
    validate_reference_duration,
)
from .hardware_limits import HardwareLimits, get_hardware_limits
from .speech_native import (
    get_speech_status,
    partition_speech_clips,
    transcribe_audio_native,
)
from .store import RECORDING_PROMPTS, StudioStore

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class VoiceUpdateRequest(BaseModel):
    name: str | None = None
    ref_text: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    is_default: bool | None = None


class VoiceEnhanceAudioRequest(BaseModel):
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)
    highpass_hz: float = Field(default=80.0, ge=0.0, le=300.0)
    denoise_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    trim_silence: bool = True
    target_rms: float = Field(default=0.09, ge=0.02, le=0.25)
    from_original: bool = True
    new_ref_text: str | None = None
    auto_transcribe: bool = False
    locale: str = Field(default="en-US", min_length=2, max_length=24)


class VoiceTranscribeRequest(BaseModel):
    locale: str = Field(default="en-US", min_length=2, max_length=24)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)
    apply: bool = False


class VoiceAutoPrepareRequest(BaseModel):
    locale: str = Field(default="en-US", min_length=2, max_length=24)
    apply_dsp: bool = True


class MergeSnippetsRequest(BaseModel):
    snippet_ids: list[str] = Field(min_length=1, max_length=20)
    include_primary: bool = False
    pause_seconds: float = Field(default=0.25, ge=0.0, le=2.0)


class TrainLoRARequest(BaseModel):
    rank: int = Field(default=8, ge=2, le=32)
    alpha: float = Field(default=16.0, ge=1.0, le=64.0)
    steps: int = Field(default=80, ge=10, le=500)
    learning_rate: float = Field(default=1.5e-4, ge=1e-6, le=5e-3)
    include_primary: bool = True
    snippet_ids: list[str] | None = None
    use_rl: bool = True
    kl_beta: float = Field(default=0.04, ge=0.0, le=0.5)
    auto_split_long: bool = False
    auto_scale_steps: bool = False
    locale: str = Field(default="en-US", min_length=2, max_length=24)


class UpdateLoRARequest(BaseModel):
    enabled: bool | None = None
    scale: float | None = Field(default=None, ge=0.0, le=1.5)


class GenerateRequest(BaseModel):
    voice_id: str
    text: str = Field(min_length=1, max_length=2000)
    seed: int | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    cfg_strength: float = Field(default=2.0, ge=0.5, le=5.0)
    nfe_step: int = Field(default=24, ge=8, le=64)
    label: str = ""
    project_id: str | None = None
    chunk_id: str | None = None


class EditRegionPayload(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    fix_duration_sec: float | None = Field(default=None, gt=0.05, le=30.0)


class FineTuneTakeRequest(BaseModel):
    target_text: str = Field(min_length=1, max_length=2000)
    regions: list[EditRegionPayload] = Field(min_length=1, max_length=8)
    seed: int | None = None
    cfg_strength: float = Field(default=2.0, ge=0.5, le=5.0)
    nfe_step: int = Field(default=32, ge=8, le=64)
    label: str = ""
    promote_to_chunk: bool = True


class ChunkInput(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    seed: int | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    cfg_strength: float = Field(default=2.0, ge=0.5, le=5.0)
    nfe_step: int = Field(default=24, ge=8, le=64)


class ChunkUpdateRequest(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=2000)
    seed: int | None = None
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    cfg_strength: float | None = Field(default=None, ge=0.5, le=5.0)
    nfe_step: int | None = Field(default=None, ge=8, le=64)
    active_take_id: str | None = None


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    voice_id: str
    pause_seconds: float = Field(default=0.45, ge=0.0, le=5.0)
    chunks: list[ChunkInput] = Field(default_factory=list)


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    voice_id: str | None = None
    pause_seconds: float | None = Field(default=None, ge=0.0, le=5.0)


class StitchRequest(BaseModel):
    pause_seconds: float | None = Field(default=None, ge=0.0, le=5.0)


class JobManager:
    """Single-worker serial job queue to prevent concurrent memory spikes."""

    def __init__(self, engine: VoiceEngine) -> None:
        self.engine = engine
        self._jobs: dict[str, dict[str, Any]] = {}
        self._started_mono: dict[str, float] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._queue: queue.Queue[tuple[str, Callable[[Callable[[str], None]], Any]] | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="voice-studio-worker", daemon=True)
        self._worker.start()

    def _snapshot(self, job: dict[str, Any]) -> dict[str, Any]:
        snap = dict(job)
        if snap["status"] == "running":
            started = self._started_mono.get(snap["id"])
            if started is not None:
                snap["elapsed_sec"] = round(max(0.0, time.monotonic() - started), 1)
        return snap

    def submit(
        self,
        kind: str,
        meta: dict[str, Any],
        fn: Callable[[Callable[[str], None]], Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        ev = cancel_event or threading.Event()
        job = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "message": "Queued...",
            "meta": meta,
            "result": None,
            "error": None,
            "created_at": _utc_now(),
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = ev
        self._queue.put((job_id, fn))
        return dict(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            all_items = [self._snapshot(j) for j in self._jobs.values()]
        running = [j for j in all_items if j["status"] == "running"]
        queued = [j for j in all_items if j["status"] == "queued"]
        done = [j for j in reversed(all_items) if j["status"] not in ("running", "queued")]
        return (running + queued + done)[:40]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._snapshot(job) if job else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if job["status"] == "queued":
                job["status"] = "failed"
                job["message"] = "Cancelled while queued."
                job["error"] = "Cancelled while queued."
                job["finished_at"] = _utc_now()
            elif job["status"] == "running":
                job["message"] = "Cancelling after current step..."
            return self._snapshot(job)

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
        self._queue.put(None)
        self._worker.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                self.engine.maybe_unload_if_idle()
                continue

            if item is None:
                break

            job_id, fn = item
            with self._lock:
                job = self._jobs[job_id]
                ev = self._cancel_events.get(job_id)
                if job["status"] != "queued" or (ev is not None and ev.is_set()):
                    self._queue.task_done()
                    continue
                started_mono = time.monotonic()
                self._started_mono[job_id] = started_mono
                job["status"] = "running"
                job["started_at"] = _utc_now()
                job["message"] = "Starting..."

            def _progress(msg: str, _job_id: str = job_id, _started: float = started_mono) -> None:
                with self._lock:
                    self._jobs[_job_id]["message"] = msg
                    self._jobs[_job_id]["elapsed_sec"] = round(time.monotonic() - _started, 1)

            try:
                result = fn(_progress)
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "completed"
                    job["message"] = "Completed"
                    job["result"] = result
                    job["finished_at"] = _utc_now()
                    job["elapsed_sec"] = round(time.monotonic() - started_mono, 1)
                    self._started_mono.pop(job_id, None)
            except Exception as exc:
                logger.exception("Voice Studio job %s failed", job_id)
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "failed"
                    job["message"] = str(exc)
                    job["error"] = str(exc)
                    job["finished_at"] = _utc_now()
                    job["elapsed_sec"] = round(time.monotonic() - started_mono, 1)
                    self._started_mono.pop(job_id, None)
            finally:
                self._queue.task_done()


PACKAGE_STATIC_DIR = Path(__file__).resolve().parent / "static"


def resolve_frontend_dist(
    frontend_dist: Path | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
    package_static_dir: Path = PACKAGE_STATIC_DIR,
) -> Path:
    """Locate compiled SPA assets from explicit path, repo frontend/dist, or packaged static dir."""
    if frontend_dist is not None:
        return frontend_dist
    repo_dist = project_root / "frontend" / "dist"
    if (repo_dist / "index.html").is_file():
        return repo_dist
    if (package_static_dir / "index.html").is_file():
        return package_static_dir
    return repo_dist


def create_app(
    *,
    store: StudioStore | None = None,
    engine: VoiceEngine | None = None,
    frontend_dist: Path | None = None,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    speech_status_fn: Callable[..., dict[str, Any]] | None = None,
    hardware_limits_fn: Callable[[], HardwareLimits] | None = None,
) -> FastAPI:
    studio_store = store or StudioStore()
    voice_engine = engine or VoiceEngine(idle_timeout_seconds=300.0)
    jobs = JobManager(voice_engine)
    run_transcribe = transcribe_fn or transcribe_audio_native
    run_speech_status = speech_status_fn or get_speech_status
    get_hw_limits = hardware_limits_fn or get_hardware_limits

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            jobs.stop()
            voice_engine.unload()

    app = FastAPI(title="Voice Studio", version=get_version(), lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:8765",
            "http://127.0.0.1:8765",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.store = studio_store
    app.state.engine = voice_engine
    app.state.jobs = jobs

    # ---------------------- System & Engine ---------------------- #

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        hw = get_hw_limits()
        return {
            "status": "ok",
            "version": get_version(),
            "engine": voice_engine.status(),
            "speech": run_speech_status(),
            "hardware": hw.to_dict(),
            "limits": {
                "max_safe_ref_sec": hw.max_safe_ref_sec,
                "ideal_min_ref_sec": hw.ideal_min_ref_sec,
                "ideal_max_ref_sec": hw.ideal_max_ref_sec,
                "max_safe_edit_sec": hw.max_safe_edit_sec,
                "max_snippet_sec": hw.max_snippet_sec,
                "max_lora_steps": hw.max_lora_steps,
                "recommended_lora_rank": hw.recommended_lora_rank,
                "recommended_lora_steps": hw.recommended_lora_steps,
            },
            "counts": {
                "voices": len(studio_store.list_voices()),
                "takes": len(studio_store.list_takes()),
                "projects": len(studio_store.list_projects()),
            },
        }

    @app.get("/api/prompts")
    def get_recording_prompts() -> dict[str, Any]:
        return {"prompts": RECORDING_PROMPTS}

    @app.post("/api/engine/unload")
    def unload_engine() -> dict[str, Any]:
        ok = voice_engine.unload()
        if not ok:
            raise HTTPException(status_code=409, detail="Cannot unload model while a job is running.")
        return {"unloaded": True, "engine": voice_engine.status()}

    # ---------------------- Voice Library ---------------------- #

    @app.get("/api/voices")
    def list_voices() -> dict[str, Any]:
        return {"voices": studio_store.list_voices()}

    @app.post("/api/voices", status_code=201)
    async def create_voice(
        name: Annotated[str, Form()],
        audio: Annotated[UploadFile, File()],
        ref_text: Annotated[str, Form()] = "",
        description: Annotated[str, Form()] = "",
        tags: Annotated[str, Form()] = "",
        is_default: Annotated[bool, Form()] = False,
        auto_crop: Annotated[bool, Form()] = False,
        locale: Annotated[str, Form()] = "en-US",
    ) -> dict[str, Any]:
        suffix = Path(audio.filename or "recording.wav").suffix.lower() or ".wav"
        if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}",
            )

        raw_bytes = await audio.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio file exceeds the 50 MB limit.")

        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        auto_transcribed = False
        auto_cropped = False
        added_snippets: list[dict[str, Any]] = []
        stt_result: dict[str, Any] | None = None
        hw = get_hw_limits()
        sub_limit_sec = hw.max_snippet_sec

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_in = Path(tmp_dir) / f"upload{suffix}"
            tmp_in.write_bytes(raw_bytes)

            resolved_text = ref_text.strip()
            if not resolved_text or auto_crop:
                try:
                    stt_result = run_transcribe(tmp_in, locale=locale)
                except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
                    if not resolved_text:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Reference transcript is empty and auto-transcription failed: {exc}",
                        ) from exc
                    logger.warning("Auto-transcribe skipped during voice import: %s", exc)

                if not resolved_text:
                    detected = str((stt_result or {}).get("text", "")).strip()
                    if not detected:
                        raise HTTPException(
                            status_code=400,
                            detail="No speech detected during auto-transcription. Please enter the reference transcript manually.",
                        )
                    resolved_text = detected
                    auto_transcribed = True

            try:
                voice = studio_store.create_voice_from_file(
                    name=name,
                    ref_text=resolved_text,
                    source_audio_path=tmp_in,
                    description=description,
                    tags=tag_list,
                    is_default=is_default,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            # Sub-limit audio (<= sub_limit_sec) is kept 100% as-is; over-limit audio splits into primary + snippets
            voice_dur = float(voice["duration_sec"])
            if auto_crop and voice_dur > sub_limit_sec:
                raw_splits = (stt_result or {}).get("recommended_splits") or partition_speech_clips(
                    (stt_result or {}).get("segments") or [],
                    voice_dur,
                    sub_limit_sec=sub_limit_sec,
                    full_text=str((stt_result or {}).get("text") or resolved_text),
                )
                try:
                    if raw_splits:
                        voice, added_snippets = studio_store.split_voice_into_clips(
                            voice["id"],
                            raw_splits,
                            apply_dsp=True,
                            max_duration_sec=sub_limit_sec,
                        )
                        auto_cropped = True
                        auto_transcribed = True
                    else:
                        rec_crop = (stt_result or {}).get("recommended_crop")
                        crop_start = float(rec_crop["start_sec"]) if rec_crop else 0.0
                        crop_end = float(rec_crop["end_sec"]) if rec_crop else min(11.0, voice_dur)
                        crop_text = str(rec_crop.get("text", "")).strip() if rec_crop else ""
                        voice = studio_store.enhance_voice_audio(
                            voice["id"],
                            start_sec=crop_start,
                            end_sec=crop_end,
                            highpass_hz=80.0,
                            denoise_strength=0.35,
                            trim_silence=True,
                            target_rms=0.09,
                            from_original=False,
                            new_ref_text=crop_text or None,
                        )
                        auto_cropped = True
                        if crop_text:
                            auto_transcribed = True
                except ValueError as exc:
                    logger.warning("Auto-split skipped during voice import: %s", exc)

        return {
            "voice": voice,
            "auto_transcribed": auto_transcribed,
            "auto_cropped": auto_cropped,
            "auto_split_count": len(added_snippets) + (1 if auto_cropped else 0),
            "added_snippets": added_snippets,
        }

    @app.patch("/api/voices/{voice_id}")
    def update_voice(voice_id: str, payload: VoiceUpdateRequest) -> dict[str, Any]:
        try:
            voice = studio_store.update_voice(
                voice_id,
                name=payload.name,
                ref_text=payload.ref_text,
                description=payload.description,
                tags=payload.tags,
                is_default=payload.is_default,
            )
            return {"voice": voice}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/voices/{voice_id}")
    def delete_voice(voice_id: str) -> dict[str, Any]:
        try:
            studio_store.delete_voice(voice_id)
            return {"deleted": voice_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/voices/{voice_id}/audio")
    def get_voice_audio(voice_id: str) -> FileResponse:
        try:
            path = studio_store.get_voice_audio_path(voice_id)
            return FileResponse(path, media_type="audio/wav", filename=f"{voice_id}.wav")
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _resolve_active_lora(voice_id: str) -> tuple[Path | None, float]:
        voice = studio_store.get_voice(voice_id)
        if not voice:
            return None, 1.0
        adapter = voice.get("lora_adapter")
        if not adapter or not adapter.get("enabled", False):
            return None, 1.0
        scale = float(adapter.get("scale", 1.0))
        if scale <= 0.0:
            return None, 0.0
        lora_path = studio_store.get_voice_lora_path(voice_id)
        return lora_path, scale

    # ---------------------- Native Speech-to-Text & Audio Converter ---------------------- #

    @app.post("/api/tools/transcribe")
    async def transcribe_audio_tool(
        audio: Annotated[UploadFile, File()],
        locale: Annotated[str, Form()] = "en-US",
        start_sec: Annotated[float | None, Form()] = None,
        end_sec: Annotated[float | None, Form()] = None,
    ) -> dict[str, Any]:
        orig_name = audio.filename or "recording.wav"
        suffix = Path(orig_name).suffix.lower() or ".wav"
        if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}",
            )

        raw_bytes = await audio.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio file exceeds the 50 MB limit.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_in = Path(tmp_dir) / f"transcribe{suffix}"
            tmp_in.write_bytes(raw_bytes)
            try:
                result = run_transcribe(
                    tmp_in,
                    locale=locale,
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"transcription": result}

    @app.post("/api/tools/convert-audio", status_code=201)
    async def convert_audio_tool(audio: Annotated[UploadFile, File()]) -> dict[str, Any]:
        orig_name = audio.filename or "recording.m4a"
        suffix = Path(orig_name).suffix.lower() or ".m4a"
        if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}",
            )

        raw_bytes = await audio.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio file exceeds the 50 MB limit.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_in = Path(tmp_dir) / f"convert{suffix}"
            tmp_in.write_bytes(raw_bytes)
            try:
                conversion = studio_store.create_temp_conversion(tmp_in, orig_name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"conversion": conversion}

    @app.get("/api/tools/conversions/{conv_id}/audio")
    def stream_converted_audio(conv_id: str) -> FileResponse:
        try:
            path, rec = studio_store.get_conversion(conv_id)
            return FileResponse(path, media_type="audio/wav", filename=rec["download_name"])
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tools/conversions/{conv_id}/download")
    def download_converted_audio(conv_id: str) -> FileResponse:
        try:
            path, rec = studio_store.get_conversion(conv_id)
            return FileResponse(
                path,
                media_type="audio/wav",
                filename=rec["download_name"],
                headers={"Content-Disposition": f'attachment; filename="{rec["download_name"]}"'},
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/voices/{voice_id}/waveform")
    def get_voice_waveform(voice_id: str, bins: int = Query(default=200, ge=32, le=800)) -> dict[str, Any]:
        try:
            path = studio_store.get_voice_audio_path(voice_id)
            return compute_waveform_peaks(path, num_bins=bins)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/voices/{voice_id}/original-audio")
    def get_voice_original_audio(voice_id: str) -> FileResponse:
        try:
            path = studio_store.get_voice_original_audio_path(voice_id)
            return FileResponse(path, media_type="audio/wav", filename=f"{voice_id}_original.wav")
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/voices/{voice_id}/transcribe")
    def transcribe_voice(
        voice_id: str,
        payload: VoiceTranscribeRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or VoiceTranscribeRequest()
        try:
            path = studio_store.get_voice_audio_path(voice_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = run_transcribe(
                path,
                locale=req.locale,
                start_sec=req.start_sec,
                end_sec=req.end_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        updated_voice: dict[str, Any] | None = None
        detected_text = str(result.get("text", "")).strip()
        if req.apply and detected_text:
            updated_voice = studio_store.update_voice(voice_id, ref_text=detected_text)

        return {"transcription": result, "voice": updated_voice}

    @app.post("/api/voices/{voice_id}/auto-prepare")
    def auto_prepare_voice(
        voice_id: str,
        payload: VoiceAutoPrepareRequest | None = None,
    ) -> dict[str, Any]:
        """Auto-transcribe and split over-limit recordings into primary + snippets (keeping sub-limit clips as-is)."""
        req = payload or VoiceAutoPrepareRequest()
        hw = get_hw_limits()
        sub_limit_sec = hw.max_snippet_sec
        try:
            voice = studio_store.get_voice(voice_id)
            if not voice:
                raise HTTPException(status_code=404, detail=f"Voice not found: {voice_id}")
            full_path = studio_store.get_voice_full_source_path(voice_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = run_transcribe(full_path, locale=req.locale)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        actual_dur = float(result.get("duration_sec") or inspect_audio(full_path)[0])
        cropped = False
        added_snippets: list[dict[str, Any]] = []

        if actual_dur > sub_limit_sec:
            splits = result.get("recommended_splits") or partition_speech_clips(
                result.get("segments") or [],
                actual_dur,
                sub_limit_sec=sub_limit_sec,
                full_text=str(result.get("text", "")),
            )
            if splits:
                voice, added_snippets = studio_store.split_voice_into_clips(
                    voice_id,
                    splits,
                    apply_dsp=req.apply_dsp,
                    max_duration_sec=sub_limit_sec,
                )
                cropped = True
            else:
                rec_crop = result.get("recommended_crop")
                crop_start = float(rec_crop["start_sec"]) if rec_crop else 0.0
                crop_end = float(rec_crop["end_sec"]) if rec_crop else min(11.0, actual_dur)
                crop_text = str((rec_crop or {}).get("text", "")).strip()
                voice = studio_store.enhance_voice_audio(
                    voice_id,
                    start_sec=crop_start,
                    end_sec=crop_end,
                    highpass_hz=80.0 if req.apply_dsp else 0.0,
                    denoise_strength=0.35 if req.apply_dsp else 0.0,
                    trim_silence=req.apply_dsp,
                    target_rms=0.09,
                    from_original=True,
                    new_ref_text=crop_text or None,
                )
                cropped = True
        else:
            # Sub-limit recording: keep audio duration as-is, only sync transcript if detected
            detected_text = str(result.get("text", "")).strip()
            if detected_text and voice_id != "builtin_default":
                voice = studio_store.update_voice(voice_id, ref_text=detected_text)

        return {
            "voice": voice,
            "transcription": result,
            "cropped": cropped,
            "split_count": (len(added_snippets) + 1) if cropped else 1,
            "added_snippets": added_snippets,
        }

    @app.post("/api/voices/{voice_id}/enhance-audio")
    def enhance_voice_audio(voice_id: str, payload: VoiceEnhanceAudioRequest) -> dict[str, Any]:
        try:
            voice = studio_store.enhance_voice_audio(
                voice_id,
                start_sec=payload.start_sec,
                end_sec=payload.end_sec,
                highpass_hz=payload.highpass_hz,
                denoise_strength=payload.denoise_strength,
                trim_silence=payload.trim_silence,
                target_rms=payload.target_rms,
                from_original=payload.from_original,
                new_ref_text=payload.new_ref_text,
            )
            auto_transcribed = False
            if payload.auto_transcribe and not (payload.new_ref_text and payload.new_ref_text.strip()):
                try:
                    updated_path = studio_store.get_voice_audio_path(voice_id)
                    stt = run_transcribe(updated_path, locale=payload.locale)
                    detected = str(stt.get("text", "")).strip()
                    if detected:
                        voice = studio_store.update_voice(voice_id, ref_text=detected)
                        auto_transcribed = True
                except (RuntimeError, ValueError, OSError, KeyError) as exc:
                    logger.warning("Post-enhance auto-transcribe failed for %s: %s", voice_id, exc)
            return {"voice": voice, "auto_transcribed": auto_transcribed}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/voices/{voice_id}/revert-audio")
    def revert_voice_audio(voice_id: str) -> dict[str, Any]:
        try:
            voice = studio_store.revert_voice_audio(voice_id)
            return {"voice": voice}
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------------- Voice Snippets & Merging ---------------------- #

    @app.post("/api/voices/{voice_id}/snippets", status_code=201)
    async def add_voice_snippet(
        voice_id: str,
        audio: Annotated[UploadFile, File()],
        text: Annotated[str, Form()] = "",
        label: Annotated[str, Form()] = "",
        locale: Annotated[str, Form()] = "en-US",
        auto_split: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        suffix = Path(audio.filename or "snippet.wav").suffix.lower() or ".wav"
        if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}",
            )

        raw_bytes = await audio.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded snippet audio is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio file exceeds the 50 MB limit.")

        hw = get_hw_limits()
        sub_limit_sec = hw.max_snippet_sec

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_in = Path(tmp_dir) / f"snippet{suffix}"
            tmp_in.write_bytes(raw_bytes)

            if auto_split:
                norm_check = Path(tmp_dir) / "probe.wav"
                probe_dur, _sr, _ch = convert_to_wav(tmp_in, norm_check, target_sr=24000)
                if probe_dur > sub_limit_sec:
                    try:
                        stt = run_transcribe(norm_check, locale=locale)
                    except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Could not auto-transcribe over-limit snippet for splitting: {exc}",
                        ) from exc
                    splits = stt.get("recommended_splits") or partition_speech_clips(
                        stt.get("segments") or [],
                        probe_dur,
                        sub_limit_sec=sub_limit_sec,
                        full_text=text.strip() or str(stt.get("text", "")),
                    )
                    try:
                        added = studio_store.add_voice_snippets_from_slices(
                            voice_id,
                            source_audio_path=norm_check,
                            clips=splits,
                            label_prefix=label,
                            source_format=suffix,
                            max_duration_sec=sub_limit_sec,
                        )
                    except KeyError as exc:
                        raise HTTPException(status_code=404, detail=str(exc)) from exc
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=str(exc)) from exc
                    return {
                        "snippet": added[0],
                        "snippets_added": added,
                        "split_count": len(added),
                        "voice": studio_store.get_voice(voice_id),
                        "auto_transcribed": True,
                    }

            resolved_text = text.strip()
            auto_transcribed = False
            if not resolved_text:
                try:
                    stt = run_transcribe(tmp_in, locale=locale)
                    resolved_text = str(stt.get("text", "")).strip()
                    auto_transcribed = bool(resolved_text)
                except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Snippet transcript is empty and auto-transcription failed: {exc}",
                    ) from exc
                if not resolved_text:
                    raise HTTPException(
                        status_code=400,
                        detail="No speech detected in snippet. Please enter the spoken transcript manually.",
                    )
            try:
                snippet = studio_store.add_voice_snippet(
                    voice_id,
                    source_audio_path=tmp_in,
                    text=resolved_text,
                    label=label,
                    source_format=suffix,
                    max_duration_sec=sub_limit_sec,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "snippet": snippet,
            "snippets_added": [snippet],
            "split_count": 1,
            "voice": studio_store.get_voice(voice_id),
            "auto_transcribed": auto_transcribed,
        }

    @app.get("/api/voices/{voice_id}/snippets/{snippet_id}/audio")
    def get_voice_snippet_audio(voice_id: str, snippet_id: str) -> FileResponse:
        try:
            path = studio_store.get_voice_snippet_audio_path(voice_id, snippet_id)
            return FileResponse(path, media_type="audio/wav", filename=f"{snippet_id}.wav")
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/voices/{voice_id}/snippets/{snippet_id}")
    def delete_voice_snippet(voice_id: str, snippet_id: str) -> dict[str, Any]:
        try:
            voice = studio_store.delete_voice_snippet(voice_id, snippet_id)
            return {"deleted": snippet_id, "voice": voice}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/voices/{voice_id}/merge-snippets")
    def merge_voice_snippets(voice_id: str, payload: MergeSnippetsRequest) -> dict[str, Any]:
        try:
            voice = studio_store.merge_voice_snippets(
                voice_id,
                payload.snippet_ids,
                include_primary=payload.include_primary,
                pause_seconds=payload.pause_seconds,
            )
            return {"voice": voice}
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------------- LoRA Voice Fine-Tuning ---------------------- #

    @app.post("/api/voices/{voice_id}/train-lora", status_code=202)
    def train_voice_lora(voice_id: str, payload: TrainLoRARequest) -> dict[str, Any]:
        hw = get_hw_limits()
        if payload.steps > hw.max_lora_steps:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Requested {payload.steps} LoRA steps exceeds the safe limit ({hw.max_lora_steps} steps) "
                    f"for {hw.chip} ({hw.memory_gb:.0f} GB {hw.memory_kind})."
                ),
            )
        try:
            voice = studio_store.get_voice(voice_id)
            if not voice:
                raise HTTPException(status_code=404, detail=f"Voice not found: {voice_id}")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        max_clip_sec = hw.max_snippet_sec
        min_clip_sec = StudioStore.MIN_SNIPPET_SEC
        auto_split_added = 0

        if payload.auto_split_long and voice_id != "builtin_default":
            try:
                full_src = studio_store.get_voice_full_source_path(voice_id)
                full_dur, _sr, _ch = inspect_audio(full_src)
                cur_dur = float(voice.get("duration_sec") or full_dur)
                # Auto-split if the current primary clip is over-limit OR the full uncropped backup hasn't been split yet
                if cur_dur > max_clip_sec or (full_dur > max_clip_sec and not voice.get("snippets")):
                    stt = run_transcribe(full_src, locale=payload.locale)
                    splits = stt.get("recommended_splits") or partition_speech_clips(
                        stt.get("segments") or [],
                        float(stt.get("duration_sec") or full_dur),
                        sub_limit_sec=max_clip_sec,
                        full_text=str(stt.get("text") or voice.get("ref_text") or ""),
                    )
                    if splits:
                        voice, created_snips = studio_store.split_voice_into_clips(
                            voice_id,
                            splits,
                            apply_dsp=True,
                            max_duration_sec=max_clip_sec,
                        )
                        auto_split_added = len(created_snips)
            except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
                logger.warning("Auto-split before LoRA training skipped for %s: %s", voice_id, exc)

        samples: list[tuple[Path, str]] = []
        too_long: list[str] = []
        too_short: list[str] = []

        if payload.include_primary:
            try:
                primary_path = studio_store.get_voice_audio_path(voice_id)
                dur = float(voice.get("duration_sec") or inspect_audio(primary_path)[0])
                if dur > max_clip_sec:
                    too_long.append(f"Primary reference ({dur:.1f}s)")
                elif dur < min_clip_sec:
                    too_short.append(f"Primary reference ({dur:.1f}s)")
                samples.append((primary_path, voice["ref_text"]))
            except FileNotFoundError:
                pass

        selected_ids = set(payload.snippet_ids) if payload.snippet_ids is not None else None
        for snip in voice.get("snippets", []):
            if selected_ids is not None and snip["id"] not in selected_ids:
                continue
            try:
                p = studio_store.get_voice_snippet_audio_path(voice_id, snip["id"])
                dur = float(snip.get("duration_sec") or inspect_audio(p)[0])
                if dur > max_clip_sec:
                    too_long.append(f"Snippet '{snip['label']}' ({dur:.1f}s)")
                elif dur < min_clip_sec:
                    too_short.append(f"Snippet '{snip['label']}' ({dur:.1f}s)")
                samples.append((p, snip["text"]))
            except (KeyError, FileNotFoundError):
                continue

        if not samples:
            raise HTTPException(
                status_code=400,
                detail="At least one audio sample with a transcript is required for LoRA training.",
            )
        if too_long:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Clips over {max_clip_sec:.1f}s cannot be used for LoRA training: {', '.join(too_long)}. "
                    "Keep every clip in the 6-12s sweet spot (use 'Auto-Prepare' to split long audio into multiple clips)."
                ),
            )
        if too_short:
            raise HTTPException(
                status_code=400,
                detail=f"Clips under {min_clip_sec:.1f}s cannot be used for LoRA training: {', '.join(too_short)}.",
            )

        effective_steps = (
            min(hw.max_lora_steps, max(payload.steps, len(samples) * 15))
            if payload.auto_scale_steps and len(samples) > 1
            else payload.steps
        )
        lora_filename, lora_out_path = studio_store.allocate_lora_path(voice_id)
        cancel_ev = threading.Event()

        def _work(progress_cb: Callable[[str], None]) -> dict[str, Any]:
            meta = voice_engine.train_lora(
                samples,
                lora_out_path,
                rank=payload.rank,
                alpha=payload.alpha,
                steps=effective_steps,
                learning_rate=payload.learning_rate,
                use_rl=payload.use_rl,
                kl_beta=payload.kl_beta,
                progress_cb=progress_cb,
                cancel_check=cancel_ev.is_set,
            )
            meta["filename"] = lora_filename
            updated_voice = studio_store.set_voice_lora(voice_id, meta)
            return {"voice": updated_voice, "lora_adapter": updated_voice["lora_adapter"]}

        job = jobs.submit(
            "lora_train",
            {
                "voice_id": voice["id"],
                "voice_name": voice["name"],
                "rank": payload.rank,
                "steps": effective_steps,
                "snippet_count": len(samples),
                "use_rl": payload.use_rl,
                "auto_split_added": auto_split_added,
            },
            _work,
            cancel_event=cancel_ev,
        )
        return {"job": job, "voice": voice, "auto_split_added": auto_split_added}

    @app.patch("/api/voices/{voice_id}/lora")
    def update_voice_lora(voice_id: str, payload: UpdateLoRARequest) -> dict[str, Any]:
        try:
            voice = studio_store.update_voice_lora(
                voice_id,
                enabled=payload.enabled,
                scale=payload.scale,
            )
            return {"voice": voice}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/voices/{voice_id}/lora")
    def delete_voice_lora(voice_id: str) -> dict[str, Any]:
        try:
            voice = studio_store.delete_voice_lora(voice_id)
            return {"voice": voice}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------------- Takes & Word-Level Fine-Tuning ---------------------- #

    @app.get("/api/takes")
    def list_takes(
        voice_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        return {"takes": studio_store.list_takes(voice_id=voice_id, project_id=project_id)}

    @app.get("/api/takes/{take_id}")
    def get_take(take_id: str) -> dict[str, Any]:
        try:
            take = studio_store.get_take(take_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not take:
            raise HTTPException(status_code=404, detail=f"Take not found: {take_id}")
        return {"take": take}

    @app.delete("/api/takes/{take_id}")
    def delete_take(take_id: str) -> dict[str, Any]:
        try:
            studio_store.delete_take(take_id)
            return {"deleted": take_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/takes/{take_id}/audio")
    def get_take_audio(take_id: str) -> FileResponse:
        try:
            path = studio_store.get_take_audio_path(take_id)
            return FileResponse(path, media_type="audio/wav", filename=f"{take_id}.wav")
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/takes/{take_id}/waveform")
    def get_take_waveform(take_id: str, bins: int = Query(default=280, ge=32, le=800)) -> dict[str, Any]:
        try:
            path = studio_store.get_take_audio_path(take_id)
            return compute_waveform_peaks(path, num_bins=bins)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/takes/{take_id}/transcribe")
    def transcribe_take(
        take_id: str,
        payload: VoiceTranscribeRequest | None = None,
    ) -> dict[str, Any]:
        """Detect word-level timestamps on a generated take for click-to-highlight word fine-tuning."""
        req = payload or VoiceTranscribeRequest()
        try:
            path = studio_store.get_take_audio_path(take_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = run_transcribe(
                path,
                locale=req.locale,
                start_sec=req.start_sec,
                end_sec=req.end_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {"transcription": result}

    @app.post("/api/generate", status_code=202)
    def generate_audio(payload: GenerateRequest) -> dict[str, Any]:
        hw = get_hw_limits()
        try:
            voice = studio_store.get_voice(payload.voice_id)
            if not voice:
                raise HTTPException(status_code=404, detail=f"Voice not found: {payload.voice_id}")
            ref_path = studio_store.get_voice_audio_path(payload.voice_id)
            validate_reference_duration(ref_path, limits=hw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        def _work(progress_cb: Callable[[str], None]) -> dict[str, Any]:
            take_id, filename, out_path = studio_store.allocate_take_file()
            lora_path, lora_scale = _resolve_active_lora(voice["id"])
            _wav, sr, seed_used = voice_engine.synthesize(
                ref_path,
                voice["ref_text"],
                payload.text,
                seed=payload.seed,
                speed=payload.speed,
                cfg_strength=payload.cfg_strength,
                nfe_step=payload.nfe_step,
                file_wave=out_path,
                lora_path=lora_path,
                lora_scale=lora_scale,
                progress_cb=progress_cb,
            )
            duration, actual_sr, _ch = inspect_audio(out_path)
            take = studio_store.register_take(
                take_id=take_id,
                voice_id=voice["id"],
                text=payload.text,
                audio_filename=filename,
                duration_sec=duration,
                sample_rate=actual_sr or sr,
                seed=seed_used,
                speed=payload.speed,
                cfg_strength=payload.cfg_strength,
                nfe_step=payload.nfe_step,
                project_id=payload.project_id,
                chunk_id=payload.chunk_id,
                label=payload.label or f"{voice['name']} take",
            )
            return {"take": take}

        job = jobs.submit(
            "generate",
            {
                "voice_id": voice["id"],
                "voice_name": voice["name"],
                "project_id": payload.project_id,
                "chunk_id": payload.chunk_id,
                "text_preview": payload.text[:80],
            },
            _work,
        )
        return {"job": job}

    @app.post("/api/takes/{take_id}/edit", status_code=202)
    def fine_tune_take(take_id: str, payload: FineTuneTakeRequest) -> dict[str, Any]:
        hw = get_hw_limits()
        try:
            source_take = studio_store.get_take(take_id)
            if not source_take:
                raise HTTPException(status_code=404, detail=f"Take not found: {take_id}")
            source_path = studio_store.get_take_audio_path(take_id)
            take_dur, _sr, _ch = inspect_audio(source_path)
            if take_dur > hw.max_safe_edit_sec:
                raise ValueError(
                    f"Source take is too long for word-level fine-tuning ({take_dur:.1f}s; "
                    f"safe limit for {hw.chip} {hw.memory_gb:.0f} GB is {hw.max_safe_edit_sec:.0f}s)."
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        regions = [
            EditRegion(
                start_sec=r.start_sec,
                end_sec=r.end_sec,
                fix_duration_sec=r.fix_duration_sec,
            )
            for r in payload.regions
        ]
        # Fail fast on invalid time spans before queuing a heavy model job.
        from .engine import validate_edit_regions

        try:
            duration_sec, _sr, _ch = inspect_audio(source_path)
            ordered = validate_edit_regions(regions, duration_sec)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        region_dicts = [
            {
                "start_sec": r.start_sec,
                "end_sec": r.end_sec,
                "fix_duration_sec": r.fix_duration_sec,
            }
            for r in ordered
        ]

        def _work(progress_cb: Callable[[str], None]) -> dict[str, Any]:
            new_take_id, filename, out_path = studio_store.allocate_take_file()
            lora_path, lora_scale = _resolve_active_lora(source_take["voice_id"])
            _wav, sr, seed_used = voice_engine.edit_speech(
                source_path,
                payload.target_text,
                ordered,
                seed=payload.seed,
                cfg_strength=payload.cfg_strength,
                nfe_step=payload.nfe_step,
                file_wave=out_path,
                lora_path=lora_path,
                lora_scale=lora_scale,
                progress_cb=progress_cb,
            )
            new_duration, actual_sr, _ch = inspect_audio(out_path)
            project_id = source_take.get("project_id") if payload.promote_to_chunk else None
            chunk_id = source_take.get("chunk_id") if payload.promote_to_chunk else None
            take = studio_store.register_take(
                take_id=new_take_id,
                voice_id=source_take["voice_id"],
                text=payload.target_text,
                audio_filename=filename,
                duration_sec=new_duration,
                sample_rate=actual_sr or sr,
                seed=seed_used,
                speed=source_take.get("speed", 1.0),
                cfg_strength=payload.cfg_strength,
                nfe_step=payload.nfe_step,
                project_id=project_id,
                chunk_id=chunk_id,
                source_take_id=source_take["id"],
                edit_regions=region_dicts,
                label=payload.label or f"Fine-tuned ({ordered[0].start_sec:.2f}s-{ordered[0].end_sec:.2f}s)",
            )
            return {"take": take}

        job = jobs.submit(
            "word_edit",
            {
                "source_take_id": take_id,
                "regions": region_dicts,
                "text_preview": payload.target_text[:80],
            },
            _work,
        )
        return {"job": job}

    # ---------------------- Projects / Monologue Scripts ---------------------- #

    @app.get("/api/projects")
    def list_projects() -> dict[str, Any]:
        return {"projects": studio_store.list_projects()}

    @app.post("/api/projects", status_code=201)
    def create_project(payload: ProjectCreateRequest) -> dict[str, Any]:
        try:
            if not studio_store.get_voice(payload.voice_id):
                raise HTTPException(status_code=404, detail=f"Voice not found: {payload.voice_id}")
            project = studio_store.create_project(
                name=payload.name,
                voice_id=payload.voice_id,
                pause_seconds=payload.pause_seconds,
                chunks=[c.model_dump() for c in payload.chunks],
            )
            return {"project": project}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}")
    def update_project(project_id: str, payload: ProjectUpdateRequest) -> dict[str, Any]:
        try:
            project = studio_store.update_project(
                project_id,
                name=payload.name,
                voice_id=payload.voice_id,
                pause_seconds=payload.pause_seconds,
            )
            return {"project": project}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        try:
            studio_store.delete_project(project_id)
            return {"deleted": project_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/chunks", status_code=201)
    def add_chunk(project_id: str, payload: ChunkInput) -> dict[str, Any]:
        try:
            chunk = studio_store.add_chunk(
                project_id,
                text=payload.text,
                seed=payload.seed,
                speed=payload.speed,
                cfg_strength=payload.cfg_strength,
                nfe_step=payload.nfe_step,
            )
            return {"chunk": chunk}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}/chunks/{chunk_id}")
    def update_chunk(project_id: str, chunk_id: str, payload: ChunkUpdateRequest) -> dict[str, Any]:
        try:
            chunk = studio_store.update_chunk(
                project_id,
                chunk_id,
                text=payload.text,
                seed=payload.seed,
                speed=payload.speed,
                cfg_strength=payload.cfg_strength,
                nfe_step=payload.nfe_step,
                active_take_id=payload.active_take_id,
            )
            return {"chunk": chunk}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}/chunks/{chunk_id}")
    def delete_chunk(project_id: str, chunk_id: str) -> dict[str, Any]:
        try:
            studio_store.delete_chunk(project_id, chunk_id)
            return {"deleted": chunk_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/stitch")
    def stitch_project(project_id: str, payload: StitchRequest | None = None) -> dict[str, Any]:
        try:
            proj = studio_store.get_project(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

        pause_sec = (
            payload.pause_seconds
            if payload is not None and payload.pause_seconds is not None
            else proj.get("pause_seconds", 0.45)
        )

        wav_paths: list[Path] = []
        missing_indices: list[int] = []
        for idx, chunk in enumerate(proj["chunks"], start=1):
            take_id = chunk.get("active_take_id")
            if not take_id:
                missing_indices.append(idx)
                continue
            try:
                wav_paths.append(studio_store.get_take_audio_path(take_id))
            except (KeyError, FileNotFoundError):
                missing_indices.append(idx)

        if not wav_paths:
            raise HTTPException(status_code=400, detail="Generate at least one line before stitching.")

        filename = f"{project_id}_master.wav"
        out_path = studio_store.exports_dir / filename
        duration_sec, sample_rate = stitch_wav_files(wav_paths, out_path, pause_seconds=pause_sec)
        updated = studio_store.set_project_stitched(project_id, filename, duration_sec)
        return {
            "project": updated,
            "stitched_duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "included_count": len(wav_paths),
            "missing_chunks": missing_indices,
        }

    @app.get("/api/projects/{project_id}/stitched")
    def get_stitched_audio(project_id: str) -> FileResponse:
        try:
            path = studio_store.get_project_stitched_path(project_id)
            return FileResponse(path, media_type="audio/wav", filename=f"{project_id}_master.wav")
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------------- Jobs ---------------------- #

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs(), "engine": voice_engine.status()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"job": job, "engine": voice_engine.status()}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = jobs.cancel_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"job": job, "engine": voice_engine.status()}

    # ---------------------- Static Frontend ---------------------- #

    dist_dir = resolve_frontend_dist(frontend_dist)
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            dist_root = dist_dir.resolve()
            candidate = (dist_root / full_path).resolve()
            if candidate != dist_root and candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist_root / "index.html")

    return app


def run_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    idle_timeout: float = 300.0,
    data_dir: str | Path | None = None,
) -> None:
    import uvicorn

    store = StudioStore(data_dir=data_dir) if data_dir is not None else None
    app = create_app(store=store, engine=VoiceEngine(idle_timeout_seconds=idle_timeout))
    uvicorn.run(app, host=host, port=port, log_level="info")
