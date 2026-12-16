from __future__ import annotations

import io
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voice_monologue.audio_utils import (
    compute_waveform_peaks,
    convert_to_wav,
    enhance_voice_wav,
    inspect_audio,
    merge_snippets_to_wav,
    stitch_wav_files,
)
from voice_monologue.engine import EditRegion, VoiceEngine, validate_edit_regions
from voice_monologue.lora import (
    apply_lora_checkpoint,
    inject_lora,
    remove_lora,
    save_lora_checkpoint,
    set_lora_scale,
)
from voice_monologue.server import create_app
from voice_monologue.store import StudioStore


def _make_wav_bytes(duration_sec: float = 1.0, sr: int = 24000, freq: float = 220.0) -> bytes:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    wave = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _write_wav(path: Path, duration_sec: float = 1.0, sr: int = 24000, freq: float = 220.0) -> None:
    path.write_bytes(_make_wav_bytes(duration_sec=duration_sec, sr=sr, freq=freq))


class FakeVoiceEngine(VoiceEngine):
    """Deterministic lightweight stand-in for F5-TTS used by tests."""

    def __init__(self) -> None:
        super().__init__(idle_timeout_seconds=300.0)
        self._fake_loaded = False
        self.last_lora_path: Path | None = None
        self.last_lora_scale: float = 1.0

    def status(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "loaded": self._fake_loaded,
            "busy": self._busy,
            "device": "cpu-mock",
            "idle_seconds": 0.0 if self._fake_loaded else None,
            "idle_timeout_seconds": self.idle_timeout_seconds,
            "active_lora": self.last_lora_path.name if self.last_lora_path else None,
        }

    def unload(self) -> bool:
        self._fake_loaded = False
        return True

    def train_lora(
        self,
        samples: list[tuple[Path, str]],
        output_path: str | Path,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        steps: int = 80,
        learning_rate: float = 1.5e-4,
        use_rl: bool = True,
        kl_beta: float = 0.04,
        progress_cb: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        self._fake_loaded = True
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Training cancelled by user.")
        if progress_cb:
            progress_cb("Training mock RL-LoRA..." if use_rl else "Training mock LoRA...")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"MOCK_LORA_WEIGHTS")
        return {
            "rank": rank,
            "alpha": alpha,
            "steps": steps,
            "learning_rate": learning_rate,
            "training_mode": "rl_advantage_flow" if use_rl else "supervised_flow",
            "use_rl": use_rl,
            "kl_beta": kl_beta,
            "mean_reward": 0.92,
            "ref_improvement_pct": 18.4,
            "target_suffixes": ["to_q", "to_k", "to_v", "to_out.0"],
            "adapter_count": 4,
            "trainable_params": 1024,
            "snippet_count": len(samples),
            "total_audio_sec": 3.0,
            "final_loss": 0.1234,
            "best_loss": 0.1111,
            "elapsed_sec": 0.2,
            "size_kb": 1.0,
            "device": "cpu-mock",
        }

    def synthesize(
        self,
        ref_file: str | Path,
        ref_text: str,
        gen_text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
        cfg_strength: float = 2.0,
        nfe_step: int = 24,
        target_rms: float = 0.1,
        cross_fade_duration: float = 0.15,
        sway_sampling_coef: float = -1.0,
        fix_duration: float | None = None,
        remove_silence: bool = False,
        file_wave: str | Path | None = None,
        lora_path: str | Path | None = None,
        lora_scale: float = 1.0,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, int, int]:
        self._fake_loaded = True
        self.last_lora_path = Path(lora_path) if lora_path is not None else None
        self.last_lora_scale = lora_scale
        if progress_cb:
            progress_cb("Synthesizing (mock)...")
        actual_seed = 42 if seed is None else int(seed)
        sr = 24000
        dur = 1.2
        t = np.linspace(0.0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
        wav = (0.2 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
        if file_wave is not None:
            sf.write(str(file_wave), wav, sr, subtype="PCM_16")
        return wav, sr, actual_seed

    def edit_speech(
        self,
        audio_path: str | Path,
        target_text: str,
        edit_regions: list[EditRegion],
        *,
        seed: int | None = None,
        cfg_strength: float = 2.0,
        nfe_step: int = 32,
        sway_sampling_coef: float = -1.0,
        target_rms: float = 0.1,
        file_wave: str | Path | None = None,
        lora_path: str | Path | None = None,
        lora_scale: float = 1.0,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, int, int]:
        self._fake_loaded = True
        self.last_lora_path = Path(lora_path) if lora_path is not None else None
        self.last_lora_scale = lora_scale
        info = sf.info(str(audio_path))
        validate_edit_regions(edit_regions, info.frames / info.samplerate)
        if progress_cb:
            progress_cb("Fine-tuning (mock)...")
        actual_seed = 99 if seed is None else int(seed)
        sr = 24000
        dur = 1.25
        t = np.linspace(0.0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
        wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        if file_wave is not None:
            sf.write(str(file_wave), wav, sr, subtype="PCM_16")
        return wav, sr, actual_seed


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        job = resp.json()["job"]
        if job["status"] in {"completed", "failed"}:
            return job
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_audio_utils_convert_waveform_and_stitch(tmp_path: Path) -> None:
    wav1 = tmp_path / "a.wav"
    wav2 = tmp_path / "b.wav"
    converted = tmp_path / "converted.wav"
    stitched = tmp_path / "stitched.wav"

    _write_wav(wav1, duration_sec=0.5, sr=24000)
    _write_wav(wav2, duration_sec=0.5, sr=16000)

    dur, sr, ch = convert_to_wav(wav1, converted)
    assert dur == pytest.approx(0.5, abs=0.01)
    assert sr == 24000
    assert ch == 1

    wf = compute_waveform_peaks(converted, num_bins=64)
    assert len(wf["peaks"]) == 64
    assert max(wf["peaks"]) == pytest.approx(1.0, abs=0.01)

    stitched_dur, stitched_sr = stitch_wav_files([wav1, wav2], stitched, pause_seconds=0.5)
    assert stitched_sr == 24000
    assert stitched_dur == pytest.approx(1.5, abs=0.02)
    check_dur, _, _ = inspect_audio(stitched)
    assert check_dur == pytest.approx(1.5, abs=0.02)


def test_validate_edit_regions() -> None:
    ordered = validate_edit_regions(
        [EditRegion(2.0, 2.6), EditRegion(0.4, 0.9, 0.6)],
        audio_duration_sec=3.5,
    )
    assert ordered[0].start_sec == 0.4
    assert ordered[1].start_sec == 2.0

    with pytest.raises(ValueError, match="overlap"):
        validate_edit_regions([EditRegion(0.4, 1.2), EditRegion(1.0, 1.6)], 3.0)

    with pytest.raises(ValueError, match="exceeds audio duration"):
        validate_edit_regions([EditRegion(2.5, 4.0)], 3.0)

    with pytest.raises(ValueError, match="greater than start"):
        validate_edit_regions([EditRegion(1.0, 1.0)], 3.0)


def test_bootstrap_imports_monologue_1_voice_and_existing_parts(tmp_path: Path) -> None:
    _write_wav(tmp_path / "my_voice.wav", duration_sec=2.0)
    for i in range(1, 7):
        _write_wav(tmp_path / f"monologue_part_{i:02d}.wav", duration_sec=1.0)

    store = StudioStore(data_dir=tmp_path / "studio_data", workspace_root=tmp_path, bootstrap=True)
    voices = store.list_voices()
    assert len(voices) == 1
    assert voices[0]["name"] == "Monologue #1"
    assert voices[0]["is_default"] is True

    projects = store.list_projects()
    assert len(projects) == 1
    assert projects[0]["name"] == "Monologue #1"
    assert len(projects[0]["chunks"]) == 7
    assert sum(1 for c in projects[0]["chunks"] if c["active_take_id"] is not None) == 6
    assert projects[0]["chunks"][6]["active_take_id"] is None


def test_full_api_voice_library_word_fine_tuning_and_stitch(tmp_path: Path) -> None:
    store = StudioStore(data_dir=tmp_path / "studio_data", workspace_root=tmp_path, bootstrap=False)
    engine = FakeVoiceEngine()
    app = create_app(store=store, engine=engine)

    with TestClient(app) as client:
        # 1. Lightweight startup: engine is NOT loaded yet.
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["engine"]["loaded"] is False

        # 2. Upload a voice clone to the library.
        resp = client.post(
            "/api/voices",
            data={
                "name": "Monologue #1",
                "ref_text": "You notice the quiet details first.",
                "description": "Calm narration voice",
                "tags": "Monologue, Calm",
                "is_default": "true",
            },
            files={"audio": ("sample.wav", _make_wav_bytes(1.5), "audio/wav")},
        )
        assert resp.status_code == 201
        voice = resp.json()["voice"]
        assert voice["name"] == "Monologue #1"
        assert voice["tags"] == ["Monologue", "Calm"]
        assert voice["is_default"] is True

        # Fetch voice audio & waveform.
        assert client.get(f"/api/voices/{voice['id']}/audio").status_code == 200
        wf = client.get(f"/api/voices/{voice['id']}/waveform?bins=64").json()
        assert len(wf["peaks"]) == 64

        # Reject path traversal in IDs.
        assert client.get("/api/voices/..%2F..%2Fetc/audio").status_code in {400, 404}

        # 3. Create a script project with 2 lines.
        proj_resp = client.post(
            "/api/projects",
            json={
                "name": "Test Script",
                "voice_id": voice["id"],
                "pause_seconds": 0.3,
                "chunks": [
                    {"text": "Nobody wants a coat. They want a feeling."},
                    {"text": "You call it heritage. You call it quiet."},
                ],
            },
        )
        assert proj_resp.status_code == 201
        project = proj_resp.json()["project"]
        chunk1 = project["chunks"][0]

        # 4. Generate audio for chunk 1.
        gen_resp = client.post(
            "/api/generate",
            json={
                "voice_id": voice["id"],
                "text": chunk1["text"],
                "seed": 42,
                "speed": 1.0,
                "nfe_step": 16,
                "project_id": project["id"],
                "chunk_id": chunk1["id"],
            },
        )
        assert gen_resp.status_code == 202
        gen_job = _wait_job(client, gen_resp.json()["job"]["id"])
        assert gen_job["status"] == "completed"
        take1 = gen_job["result"]["take"]
        assert take1["project_id"] == project["id"]
        assert take1["chunk_id"] == chunk1["id"]

        # 5. Word-level fine-tune on take 1.
        bad_edit = client.post(
            f"/api/takes/{take1['id']}/edit",
            json={
                "target_text": "Nobody wants a coat. They want a presence.",
                "regions": [{"start_sec": 0.8, "end_sec": 9.9}],
            },
        )
        assert bad_edit.status_code == 400

        edit_resp = client.post(
            f"/api/takes/{take1['id']}/edit",
            json={
                "target_text": "Nobody wants a coat. They want a presence.",
                "regions": [{"start_sec": 0.7, "end_sec": 1.15}],
                "seed": 77,
                "nfe_step": 24,
                "promote_to_chunk": True,
            },
        )
        assert edit_resp.status_code == 202
        edit_job = _wait_job(client, edit_resp.json()["job"]["id"])
        assert edit_job["status"] == "completed"
        tuned_take = edit_job["result"]["take"]
        assert tuned_take["source_take_id"] == take1["id"]
        assert tuned_take["text"] == "Nobody wants a coat. They want a presence."
        assert len(tuned_take["edit_regions"]) == 1

        # Verify chunk 1 automatically promoted the fine-tuned take and preserved history.
        updated_proj = client.get("/api/projects").json()["projects"][0]
        assert updated_proj["chunks"][0]["active_take_id"] == tuned_take["id"]
        assert updated_proj["chunks"][0]["take_ids"] == [take1["id"], tuned_take["id"]]

        # 6. Stitch project and download master WAV.
        stitch_resp = client.post(f"/api/projects/{project['id']}/stitch", json={"pause_seconds": 0.4})
        assert stitch_resp.status_code == 200
        stitch_data = stitch_resp.json()
        assert stitch_data["included_count"] == 1
        assert stitch_data["missing_chunks"] == [2]
        assert client.get(f"/api/projects/{project['id']}/stitched").status_code == 200

        # 7. Unload engine to free RAM/GPU.
        unload_resp = client.post("/api/engine/unload")
        assert unload_resp.status_code == 200
        assert unload_resp.json()["engine"]["loaded"] is False


def test_dsp_enhance_crop_and_merge_snippets(tmp_path: Path) -> None:
    sr = 24000
    # 0.5s silence + 1.0s tone with low-frequency rumble + 0.5s silence
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    speech = (0.2 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 30 * t)).astype(np.float32)
    raw = np.concatenate([silence, speech, silence])
    src = tmp_path / "noisy.wav"
    sf.write(str(src), raw, sr, subtype="PCM_16")

    out = tmp_path / "clean.wav"
    dur, out_sr, ch = enhance_voice_wav(
        src,
        out,
        highpass_hz=80.0,
        denoise_strength=0.35,
        trim_silence=True,
        target_rms=0.09,
    )
    assert out_sr == 24000
    assert ch == 1
    assert 0.8 <= dur <= 1.35

    cropped = tmp_path / "cropped.wav"
    crop_dur, _, _ = enhance_voice_wav(src, cropped, start_sec=0.5, end_sec=1.1, trim_silence=False)
    assert crop_dur == pytest.approx(0.6, abs=0.03)

    s1 = tmp_path / "s1.wav"
    s2 = tmp_path / "s2.wav"
    _write_wav(s1, duration_sec=0.8)
    _write_wav(s2, duration_sec=0.7)
    merged = tmp_path / "merged.wav"
    m_dur, m_sr, _ = merge_snippets_to_wav([s1, s2], merged, pause_seconds=0.25)
    assert m_sr == 24000
    assert m_dur == pytest.approx(1.75, abs=0.05)


def test_lora_inject_save_reload_and_remove(tmp_path: Path) -> None:
    import torch
    from torch import nn

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(16, 16)
            self.to_v = nn.Linear(16, 16)
            self.other = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.other(self.to_q(x) + self.to_v(x))

    torch.manual_seed(0)
    model = TinyBlock().eval()
    x = torch.randn(2, 16)
    base_out = model(x).detach().clone()

    replaced = inject_lora(model, rank=4, alpha=8.0, dropout=0.0)
    assert set(replaced) == {"to_q", "to_v"}
    # Zero-init lora_B guarantees identical initial output
    assert torch.allclose(model(x), base_out, atol=1e-6)

    # Perturb lora_B so adapter produces a measurable delta
    with torch.no_grad():
        model.to_q.lora_B.fill_(0.25)
    adapted_out = model(x).detach().clone()
    assert not torch.allclose(adapted_out, base_out, atol=1e-4)

    ckpt = tmp_path / "voice_lora.pt"
    size_kb = save_lora_checkpoint(
        ckpt,
        model,
        {
            "rank": 4,
            "alpha": 8.0,
            "target_suffixes": ["to_q", "to_v"],
            "steps": 10,
        },
    )
    assert size_kb >= 1

    # Removing LoRA restores exact original nn.Linear modules and output
    removed_count = remove_lora(model)
    assert removed_count == 2
    assert isinstance(model.to_q, nn.Linear)
    assert torch.allclose(model(x), base_out, atol=1e-6)

    # Reloading checkpoint reproduces adapted output and supports dynamic scale=0
    apply_lora_checkpoint(model, ckpt, scale=1.0)
    assert torch.allclose(model(x), adapted_out, atol=1e-5)
    set_lora_scale(model, 0.0)
    assert torch.allclose(model(x), base_out, atol=1e-6)


def test_ios_m4a_conversion_via_afconvert(tmp_path: Path) -> None:
    import shutil
    import subprocess

    afconvert = shutil.which("afconvert")
    if not afconvert:
        pytest.skip("afconvert not available on this OS")

    src_wav = tmp_path / "memo_src.wav"
    m4a_file = tmp_path / "New Recording.m4a"
    _write_wav(src_wav, duration_sec=1.2, sr=48000)
    proc = subprocess.run(
        [afconvert, "-f", "m4af", "-d", "aac", str(src_wav), str(m4a_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"Could not encode sample m4a: {proc.stderr}")

    out_wav = tmp_path / "memo_out.wav"
    dur, sr, ch = convert_to_wav(m4a_file, out_wav, target_sr=24000)
    assert sr == 24000
    assert ch == 1
    assert dur == pytest.approx(1.2, abs=0.12)


def test_voice_enhancer_snippets_lora_and_converter_api(tmp_path: Path) -> None:
    store = StudioStore(data_dir=tmp_path / "studio_data", workspace_root=tmp_path, bootstrap=False)
    engine = FakeVoiceEngine()
    app = create_app(store=store, engine=engine)

    with TestClient(app) as client:
        # Create voice
        v_resp = client.post(
            "/api/voices",
            data={"name": "Daniel", "ref_text": "Initial reference recording."},
            files={"audio": ("ref.wav", _make_wav_bytes(2.0), "audio/wav")},
        )
        assert v_resp.status_code == 201
        vid = v_resp.json()["voice"]["id"]

        # Enhance + crop voice audio
        enh_resp = client.post(
            f"/api/voices/{vid}/enhance-audio",
            json={
                "start_sec": 0.2,
                "end_sec": 1.4,
                "highpass_hz": 80.0,
                "denoise_strength": 0.4,
                "trim_silence": False,
                "new_ref_text": "Cropped crisp reference.",
            },
        )
        assert enh_resp.status_code == 200
        enh_voice = enh_resp.json()["voice"]
        assert enh_voice["enhanced"] is True
        assert enh_voice["original_audio_filename"] is not None
        assert enh_voice["duration_sec"] == pytest.approx(1.2, abs=0.05)
        assert enh_voice["ref_text"] == "Cropped crisp reference."
        assert client.get(f"/api/voices/{vid}/original-audio").status_code == 200

        # Revert back to original
        rev_resp = client.post(f"/api/voices/{vid}/revert-audio")
        assert rev_resp.status_code == 200
        assert rev_resp.json()["voice"]["enhanced"] is False
        assert rev_resp.json()["voice"]["duration_sec"] == pytest.approx(2.0, abs=0.05)

        # Add two snippets and merge them into primary
        s1_resp = client.post(
            f"/api/voices/{vid}/snippets",
            data={"label": "Calm", "text": "Look at the room."},
            files={"audio": ("s1.wav", _make_wav_bytes(1.0), "audio/wav")},
        )
        assert s1_resp.status_code == 201
        s1_id = s1_resp.json()["snippet"]["id"]
        assert client.get(f"/api/voices/{vid}/snippets/{s1_id}/audio").status_code == 200

        s2_resp = client.post(
            f"/api/voices/{vid}/snippets",
            data={"label": "Quiet", "text": "Nobody wants a coat."},
            files={"audio": ("s2.wav", _make_wav_bytes(1.1), "audio/wav")},
        )
        assert s2_resp.status_code == 201
        s2_id = s2_resp.json()["snippet"]["id"]

        merge_resp = client.post(
            f"/api/voices/{vid}/merge-snippets",
            json={"snippet_ids": [s1_id, s2_id], "include_primary": False, "pause_seconds": 0.25},
        )
        assert merge_resp.status_code == 200
        merged_voice = merge_resp.json()["voice"]
        assert merged_voice["ref_text"] == "Look at the room. Nobody wants a coat."
        assert merged_voice["duration_sec"] == pytest.approx(2.35, abs=0.08)

        # Train LoRA job
        train_resp = client.post(
            f"/api/voices/{vid}/train-lora",
            json={"rank": 8, "alpha": 16.0, "steps": 40, "include_primary": True},
        )
        assert train_resp.status_code == 202
        train_job = _wait_job(client, train_resp.json()["job"]["id"])
        assert train_job["status"] == "completed"
        adapter = train_job["result"]["lora_adapter"]
        assert adapter["enabled"] is True
        assert adapter["snippet_count"] == 3

        # Adjust LoRA scale and confirm synthesis receives active LoRA
        patch_lora = client.patch(f"/api/voices/{vid}/lora", json={"enabled": True, "scale": 0.85})
        assert patch_lora.status_code == 200
        assert patch_lora.json()["voice"]["lora_adapter"]["scale"] == 0.85

        gen_resp = client.post("/api/generate", json={"voice_id": vid, "text": "Testing LoRA synthesis."})
        assert gen_resp.status_code == 202
        gen_job = _wait_job(client, gen_resp.json()["job"]["id"])
        assert gen_job["status"] == "completed"
        assert engine.last_lora_path is not None
        assert engine.last_lora_scale == pytest.approx(0.85, abs=1e-4)

        # Delete LoRA and snippet
        assert client.delete(f"/api/voices/{vid}/lora").status_code == 200
        assert client.delete(f"/api/voices/{vid}/snippets/{s1_id}").status_code == 200

        # Standalone audio converter tool (.m4a/.wav -> 24 kHz WAV)
        conv_resp = client.post(
            "/api/tools/convert-audio",
            files={"audio": ("New Recording 5.wav", _make_wav_bytes(1.3, sr=44100), "audio/wav")},
        )
        assert conv_resp.status_code == 201
        conv = conv_resp.json()["conversion"]
        assert conv["sample_rate"] == 24000
        assert conv["download_name"] == "New_Recording_5.wav"
        assert client.get(f"/api/tools/conversions/{conv['id']}/audio").status_code == 200
        dl = client.get(f"/api/tools/conversions/{conv['id']}/download")
        assert dl.status_code == 200
        assert "attachment" in dl.headers.get("content-disposition", "")


def test_engine_status_is_lock_free_during_busy_lock() -> None:
    import threading

    from voice_monologue.engine import VoiceEngine

    engine = VoiceEngine()
    acquired = threading.Event()
    release = threading.Event()

    def _hold_lock() -> None:
        with engine._lock:
            engine._busy = True
            acquired.set()
            release.wait(timeout=5.0)
            engine._busy = False

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert acquired.wait(timeout=2.0)

    try:
        t0 = time.monotonic()
        status = engine.status()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"status() blocked for {elapsed:.2f}s while _lock was held"
        assert status["busy"] is True
        assert engine.unload() is False
    finally:
        release.set()
        holder.join(timeout=2.0)


def test_clip_length_guardrails_for_snippets_and_lora(tmp_path: Path) -> None:
    store = StudioStore(tmp_path / "studio_data")
    engine = FakeVoiceEngine()
    app = create_app(store=store, engine=engine)

    with TestClient(app) as client:
        # Primary voice is 15.0s (over the 12.5s LoRA cap)
        create_resp = client.post(
            "/api/voices",
            data={"name": "Long Voice", "ref_text": "Long sample transcript."},
            files={"audio": ("long.wav", _make_wav_bytes(15.0), "audio/wav")},
        )
        assert create_resp.status_code == 201
        vid = create_resp.json()["voice"]["id"]

        # Adding a >12.5s snippet must be rejected with HTTP 400
        long_snip = client.post(
            f"/api/voices/{vid}/snippets",
            data={"label": "Too long", "text": "Way too long for a single snippet."},
            files={"audio": ("huge.wav", _make_wav_bytes(18.0), "audio/wav")},
        )
        assert long_snip.status_code == 400
        assert "12.5s" in long_snip.json()["detail"]

        # Starting LoRA with the 15.0s primary clip included must be rejected fast (HTTP 400)
        bad_train = client.post(
            f"/api/voices/{vid}/train-lora",
            json={"rank": 4, "alpha": 8.0, "steps": 20, "include_primary": True},
        )
        assert bad_train.status_code == 400
        assert "12.5s" in bad_train.json()["detail"]

        # Adding a valid 8.0s snippet and training without the oversized primary clip succeeds
        good_snip = client.post(
            f"/api/voices/{vid}/snippets",
            data={"label": "Clean 8s", "text": "Keep your voice steady and clear."},
            files={"audio": ("good.wav", _make_wav_bytes(8.0), "audio/wav")},
        )
        assert good_snip.status_code == 201

        ok_train = client.post(
            f"/api/voices/{vid}/train-lora",
            json={"rank": 4, "alpha": 8.0, "steps": 20, "include_primary": False},
        )
        assert ok_train.status_code == 202
        job = _wait_job(client, ok_train.json()["job"]["id"])
        assert job["status"] == "completed"


def test_dynamic_hardware_limits_scaling_across_tiers() -> None:
    from voice_monologue.hardware_limits import (
        compute_hardware_limits,
        get_hardware_limits,
    )

    compact_mps = compute_hardware_limits(
        os_name="macOS",
        os_version="26.0",
        arch="arm64",
        chip="Apple M2",
        cpu_cores=8,
        accelerator="mps",
        memory_gb=8.0,
        memory_kind="unified",
    )
    standard_mps = compute_hardware_limits(
        os_name="macOS",
        os_version="26.7",
        arch="arm64",
        chip="Apple M5",
        cpu_cores=10,
        accelerator="mps",
        memory_gb=16.0,
        memory_kind="unified",
    )
    pro_mps = compute_hardware_limits(
        os_name="macOS",
        os_version="26.7",
        arch="arm64",
        chip="Apple M4 Pro",
        cpu_cores=14,
        accelerator="mps",
        memory_gb=32.0,
        memory_kind="unified",
    )
    ultra_mps = compute_hardware_limits(
        os_name="macOS",
        os_version="26.7",
        arch="arm64",
        chip="Apple M4 Max",
        cpu_cores=16,
        accelerator="mps",
        memory_gb=64.0,
        memory_kind="unified",
    )

    assert compact_mps.tier == "compact"
    assert standard_mps.tier == "standard"
    assert pro_mps.tier == "pro"
    assert ultra_mps.tier == "ultra"
    assert compact_mps.max_safe_ref_sec < standard_mps.max_safe_ref_sec < pro_mps.max_safe_ref_sec < ultra_mps.max_safe_ref_sec
    assert compact_mps.max_lora_steps < standard_mps.max_lora_steps < pro_mps.max_lora_steps < ultra_mps.max_lora_steps

    live = get_hardware_limits()
    assert live.memory_gb > 0
    assert live.max_safe_ref_sec >= live.ideal_max_ref_sec


def test_reference_duration_crash_guardrail_on_generate(tmp_path: Path) -> None:
    from voice_monologue.hardware_limits import get_hardware_limits

    limits = get_hardware_limits()
    oversized_sec = limits.max_safe_ref_sec + 12.0

    store = StudioStore(tmp_path / "studio_data")
    engine = FakeVoiceEngine()
    app = create_app(store=store, engine=engine)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        health_body = health.json()
        assert "hardware" in health_body
        assert "limits" in health_body
        assert health_body["limits"]["max_safe_ref_sec"] == limits.max_safe_ref_sec

        # Upload a 71s-style long reference recording with auto_crop disabled
        create_resp = client.post(
            "/api/voices",
            data={
                "name": "Uncropped 80s Tape",
                "ref_text": "A full seventy second monologue that would exhaust MPS attention memory.",
                "auto_crop": "false",
            },
            files={"audio": ("monologue_71s.wav", _make_wav_bytes(oversized_sec), "audio/wav")},
        )
        assert create_resp.status_code == 201
        vid = create_resp.json()["voice"]["id"]

        # Generating with an uncropped oversized reference must fail fast with HTTP 400 instead of queueing an OOM crash
        bad_gen = client.post(
            "/api/generate",
            json={"voice_id": vid, "text": "Welcome back to 1986."},
        )
        assert bad_gen.status_code == 400
        assert "Auto-Prepare" in bad_gen.json()["detail"] or "exceeds" in bad_gen.json()["detail"].lower()


def test_auto_transcribe_smart_crop_and_take_word_segments(tmp_path: Path) -> None:
    from voice_monologue.speech_native import recommend_reference_crop

    fake_segments = [
        {"text": "Tonight", "start_sec": 1.0, "end_sec": 1.5},
        {"text": "on", "start_sec": 1.55, "end_sec": 1.75},
        {"text": "neon", "start_sec": 1.8, "end_sec": 2.2},
        {"text": "airwaves", "start_sec": 2.25, "end_sec": 2.9},
        {"text": "we", "start_sec": 3.0, "end_sec": 3.2},
        {"text": "ride", "start_sec": 3.25, "end_sec": 3.7},
        {"text": "into", "start_sec": 3.75, "end_sec": 4.1},
        {"text": "midnight.", "start_sec": 4.15, "end_sec": 8.6},
        {"text": "Stay", "start_sec": 10.2, "end_sec": 10.7},
        {"text": "tuned.", "start_sec": 10.8, "end_sec": 11.4},
    ]

    def _fake_transcribe(
        audio_path: Path,
        *,
        locale: str = "en-US",
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> dict[str, Any]:
        dur, _sr, _ch = inspect_audio(audio_path)
        crop = recommend_reference_crop(fake_segments, dur)
        return {
            "text": " ".join(s["text"] for s in fake_segments),
            "locale": locale,
            "duration_sec": dur,
            "segments": fake_segments,
            "engine": "mock-apple-speechanalyzer",
            "recommended_crop": crop,
        }

    store = StudioStore(tmp_path / "studio_data")
    engine = FakeVoiceEngine()
    app = create_app(store=store, engine=engine, transcribe_fn=_fake_transcribe)

    with TestClient(app) as client:
        # Create a 22s voice WITHOUT providing ref_text -> auto-transcribes & smart-crops to <= 12s while keeping backup
        create_resp = client.post(
            "/api/voices",
            data={"name": "80s FM Host", "ref_text": "", "auto_crop": "true"},
            files={"audio": ("host_22s.wav", _make_wav_bytes(22.0), "audio/wav")},
        )
        assert create_resp.status_code == 201
        body = create_resp.json()
        voice = body["voice"]
        assert voice["ref_text"] != ""
        assert voice["duration_sec"] < 14.0
        assert voice["original_audio_filename"] is not None

        # Generate a take and verify word-chip timestamp extraction via /api/takes/{id}/transcribe
        gen_resp = client.post(
            "/api/generate",
            json={"voice_id": voice["id"], "text": "Tonight on neon airwaves we ride into midnight."},
        )
        assert gen_resp.status_code == 202
        gen_job = _wait_job(client, gen_resp.json()["job"]["id"])
        assert gen_job["status"] == "completed"
        take_id = gen_job["result"]["take"]["id"]

        tx_resp = client.post(f"/api/takes/{take_id}/transcribe", json={})
        assert tx_resp.status_code == 200
        segments = tx_resp.json()["transcription"]["segments"]
        assert len(segments) == len(fake_segments)
        assert segments[0]["text"] == "Tonight"


def test_sub_limit_kept_intact_and_over_limit_auto_splits_onto_snippets(tmp_path: Path) -> None:
    from voice_monologue.speech_native import (
        partition_speech_clips,
        recommend_reference_crop,
    )

    multi_sentence_segments = [
        {"text": "First", "start_sec": 0.5, "end_sec": 1.0},
        {"text": "sentence", "start_sec": 1.1, "end_sec": 2.0},
        {"text": "lands", "start_sec": 2.1, "end_sec": 3.2},
        {"text": "cleanly.", "start_sec": 3.3, "end_sec": 7.5},
        {"text": "Second", "start_sec": 8.0, "end_sec": 8.7},
        {"text": "sentence", "start_sec": 8.8, "end_sec": 9.8},
        {"text": "carries", "start_sec": 9.9, "end_sec": 11.0},
        {"text": "warmth.", "start_sec": 11.1, "end_sec": 15.6},
        {"text": "Third", "start_sec": 16.0, "end_sec": 16.8},
        {"text": "sentence", "start_sec": 16.9, "end_sec": 18.2},
        {"text": "closes", "start_sec": 18.3, "end_sec": 19.6},
        {"text": "strong.", "start_sec": 19.7, "end_sec": 23.2},
    ]

    def _fake_transcribe(
        audio_path: Path,
        *,
        locale: str = "en-US",
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> dict[str, Any]:
        dur, _sr, _ch = inspect_audio(audio_path)
        active_segs = [s for s in multi_sentence_segments if s["end_sec"] <= dur + 0.5]
        if not active_segs:
            active_segs = [{"text": "Short sub limit take.", "start_sec": 0.1, "end_sec": min(dur, 6.0)}]
        full_txt = " ".join(s["text"] for s in active_segs)
        return {
            "text": full_txt,
            "locale": locale,
            "duration_sec": dur,
            "segments": active_segs,
            "engine": "mock-apple-speechanalyzer",
            "recommended_crop": recommend_reference_crop(active_segs, dur),
            "recommended_splits": partition_speech_clips(active_segs, dur, sub_limit_sec=12.5, full_text=full_txt),
        }

    store = StudioStore(tmp_path / "studio_data")
    engine = FakeVoiceEngine()
    app = create_app(store=store, engine=engine, transcribe_fn=_fake_transcribe)

    with TestClient(app) as client:
        # 1. Sub-limit recording (8.0s <= 12.5s) MUST be kept intact as-is with zero split snippets
        sub_resp = client.post(
            "/api/voices",
            data={"name": "Sub Limit Voice", "ref_text": "", "auto_crop": "true"},
            files={"audio": ("sub_8s.wav", _make_wav_bytes(8.0), "audio/wav")},
        )
        assert sub_resp.status_code == 201
        sub_body = sub_resp.json()
        assert sub_body["auto_cropped"] is False
        assert sub_body["voice"]["original_audio_filename"] is None
        assert len(sub_body["voice"]["snippets"]) == 0
        assert 7.9 <= sub_body["voice"]["duration_sec"] <= 8.1

        # Auto-prepare on sub-limit also keeps it intact as-is
        sub_prep = client.post(f"/api/voices/{sub_body['voice']['id']}/auto-prepare", json={})
        assert sub_prep.status_code == 200
        assert sub_prep.json()["cropped"] is False
        assert len(sub_prep.json()["voice"]["snippets"]) == 0

        # 2. Over-limit recording (24.0s > 12.5s) MUST auto-split into 1 primary + 2 added snippets
        over_resp = client.post(
            "/api/voices",
            data={"name": "Over Limit 80s Tape", "ref_text": "", "auto_crop": "true"},
            files={"audio": ("over_24s.wav", _make_wav_bytes(24.0), "audio/wav")},
        )
        assert over_resp.status_code == 201
        over_body = over_resp.json()
        over_voice = over_body["voice"]
        assert over_body["auto_cropped"] is True
        assert over_voice["duration_sec"] <= 12.5
        assert over_voice["original_audio_filename"] is not None
        assert len(over_voice["snippets"]) == 2
        assert all(1.0 <= s["duration_sec"] <= 12.5 for s in over_voice["snippets"])

        # 3. Dropping another over-limit recording onto /snippets with auto_split=true appends multiple snippets
        snip_resp = client.post(
            f"/api/voices/{over_voice['id']}/snippets",
            data={"label": "Bonus Tape", "auto_split": "true"},
            files={"audio": ("bonus_24s.wav", _make_wav_bytes(24.0), "audio/wav")},
        )
        assert snip_resp.status_code == 201
        assert snip_resp.json()["split_count"] == 3
        assert len(snip_resp.json()["voice"]["snippets"]) == 5

        # 4. Training RL-LoRA automatically trains across all 1 + 5 = 6 clips
        train_resp = client.post(
            f"/api/voices/{over_voice['id']}/train-lora",
            json={"rank": 8, "steps": 40, "use_rl": True, "auto_split_long": True},
        )
        assert train_resp.status_code == 202
        train_job = _wait_job(client, train_resp.json()["job"]["id"])
        assert train_job["status"] == "completed"
        adapter = train_job["result"]["lora_adapter"]
        assert adapter["use_rl"] is True
        assert adapter["training_mode"] == "rl_advantage_flow"
        assert adapter["snippet_count"] == 6


def test_rl_advantage_flow_lora_training_across_multi_clips(tmp_path: Path) -> None:
    import torch
    from torch import nn

    from voice_monologue.lora import compute_clip_quality_reward, train_voice_lora

    class _MiniDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(16, 16)
            self.to_k = nn.Linear(16, 16)
            self.to_v = nn.Linear(16, 16)
            self.to_out = nn.Sequential(nn.Linear(16, 16))

        def forward(
            self,
            *,
            x: torch.Tensor,
            cond: torch.Tensor,
            text: torch.Tensor,
            time: torch.Tensor,
            drop_audio_cond: bool,
            drop_text: bool,
            mask: torch.Tensor,
        ) -> torch.Tensor:
            assert text.shape[0] == x.shape[0], f"Batch mismatch: text={text.shape}, x={x.shape}"
            h = torch.tanh(self.to_q(x) + self.to_k(cond) + self.to_v(x))
            return self.to_out(h)

    class _MockMel(nn.Module):
        def forward(self, wave: torch.Tensor) -> torch.Tensor:
            frames = max(16, wave.shape[-1] // 256)
            trimmed = wave[:, : frames * 16]
            return trimmed.reshape(wave.shape[0], 16, frames)

    class _MockCFM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mel_spec = _MockMel()
            self.frac_lengths_mask = (0.7, 1.0)
            self.vocab_char_map = {chr(c): i for i, c in enumerate(range(32, 127), start=1)}
            self.audio_drop_prob = 0.2
            self.cond_drop_prob = 0.1
            self.transformer = _MiniDiT()

    clip_a = tmp_path / "clip_a.wav"
    clip_b = tmp_path / "clip_b.wav"
    clip_a.write_bytes(_make_wav_bytes(6.0, freq=220.0))
    clip_b.write_bytes(_make_wav_bytes(7.5, freq=330.0))

    wave_np = np.sin(np.linspace(0, 80.0, 24000 * 6, dtype=np.float32)) * 0.25
    q_score = compute_clip_quality_reward(wave_np, 24000, "Neon lights shimmer across the coastal highway tonight.")
    assert 0.55 <= q_score <= 1.35

    out_ckpt = tmp_path / "rl_voice.pt"
    model = _MockCFM()
    meta = train_voice_lora(
        model,
        [
            (clip_a, "Neon lights shimmer across the coastal highway tonight."),
            (clip_b, "Turn the radio dial past midnight and listen closely."),
        ],
        output_path=out_ckpt,
        rank=4,
        alpha=8.0,
        steps=18,
        learning_rate=3e-3,
        use_rl=True,
        kl_beta=0.04,
    )
    assert out_ckpt.exists()
    assert meta["use_rl"] is True
    assert meta["training_mode"] == "rl_advantage_flow"
    assert meta["snippet_count"] == 2
    assert meta["adapted_layers"] == 4
    assert isinstance(meta["mean_reward"], float)


def test_job_ordering_cancellation_and_fp16_lora_stability() -> None:
    import threading
    import time

    import torch
    from torch import nn

    from voice_monologue.lora import LoRALinear
    from voice_monologue.server import JobManager

    # 1. Float16 base Linear keeps float32 LoRA master weights without dtype mismatch
    base_fp16 = nn.Linear(16, 16).to(dtype=torch.float16)
    wrapped = LoRALinear(base_fp16, rank=4, alpha=8.0, dropout=0.0, scale=1.0)
    assert wrapped.lora_A.dtype == torch.float32
    assert wrapped.lora_B.dtype == torch.float32
    out = wrapped(torch.randn(2, 5, 16, dtype=torch.float16))
    assert out.dtype == torch.float16

    # 2. JobManager places running jobs ahead of queued jobs, computes live elapsed_sec, and cancels queued jobs
    gate = threading.Event()
    entered = threading.Event()
    mgr = JobManager(VoiceEngine(idle_timeout_seconds=0.0))
    try:
        j1 = mgr.submit("lora_train", {"voice_name": "enhance"}, lambda _cb: (entered.set(), gate.wait(2.0)))
        assert entered.wait(1.0)
        time.sleep(0.12)
        j2 = mgr.submit("lora_train", {"voice_name": "Monologue #1"}, lambda _cb: {"ok": True})

        listed = mgr.list_jobs()
        assert listed[0]["id"] == j1["id"]
        assert listed[0]["status"] == "running"
        assert listed[0]["elapsed_sec"] >= 0.1
        assert listed[1]["id"] == j2["id"]
        assert listed[1]["status"] == "queued"

        cancelled = mgr.cancel_job(j2["id"])
        assert cancelled is not None
        assert cancelled["status"] == "failed"
        assert "Cancelled" in cancelled["message"]
    finally:
        gate.set()
        mgr.stop()


def test_version_file_sync_and_docs_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import tomllib

    import voice_monologue
    from voice_monologue import engine as engine_mod

    repo_root = engine_mod.PROJECT_ROOT
    version_file = repo_root / "VERSION"
    assert version_file.is_file()
    canonical_version = version_file.read_text(encoding="utf-8").strip()
    assert canonical_version and not canonical_version.startswith("v")

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == canonical_version

    pkg_json = json.loads((repo_root / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert pkg_json["version"] == canonical_version

    assert voice_monologue.__version__ == canonical_version
    assert voice_monologue.get_version() == canonical_version

    # Verify v-prefix stripping on custom VERSION files
    custom_ver = tmp_path / "VERSION"
    custom_ver.write_text("v1.2.3\n", encoding="utf-8")
    monkeypatch.setattr(engine_mod, "VERSION_FILE", custom_ver)
    assert engine_mod.get_version() == "1.2.3"
    monkeypatch.undo()

    # Verify /api/health returns canonical version
    store = StudioStore(data_dir=tmp_path / "ver_data", bootstrap=False)
    app = create_app(store=store, engine=FakeVoiceEngine())
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["version"] == canonical_version

    # Verify required documentation & auto-generated CHANGELOG exist without em dashes
    for rel_doc in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "docs/QUICKSTART.md", "docs/TUTORIALS.md"):
        doc_path = repo_root / rel_doc
        assert doc_path.is_file(), f"Missing documentation file: {rel_doc}"
        text = doc_path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found forbidden em dash in {rel_doc}"

    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    assert f"version-{canonical_version}-" in readme_text, "README.md version badge is out of sync with VERSION"


def test_exact_boundary_invariants_for_hardware_validation_and_lora(tmp_path: Path) -> None:
    import torch
    from torch import nn

    from voice_monologue.engine import validate_reference_duration
    from voice_monologue.hardware_limits import compute_hardware_limits
    from voice_monologue.lora import LoRALinear
    from voice_monologue.speech_native import partition_speech_clips

    base_kwargs = {
        "os_name": "Darwin",
        "os_version": "26.0",
        "arch": "arm64",
        "chip": "Apple M5",
        "cpu_cores": 10,
        "memory_kind": "unified",
    }
    assert compute_hardware_limits(accelerator="mps", memory_gb=10.0, **base_kwargs).tier == "compact"
    assert compute_hardware_limits(accelerator="mps", memory_gb=10.1, **base_kwargs).tier == "standard"
    assert compute_hardware_limits(accelerator="mps", memory_gb=20.0, **base_kwargs).tier == "standard"
    assert compute_hardware_limits(accelerator="mps", memory_gb=20.1, **base_kwargs).tier == "pro"
    assert compute_hardware_limits(accelerator="mps", memory_gb=36.0, **base_kwargs).tier == "pro"
    assert compute_hardware_limits(accelerator="mps", memory_gb=36.1, **base_kwargs).tier == "ultra"

    assert compute_hardware_limits(accelerator="cuda", memory_gb=7.9, **base_kwargs).tier == "compact"
    assert compute_hardware_limits(accelerator="cuda", memory_gb=8.0, **base_kwargs).tier == "standard"
    assert compute_hardware_limits(accelerator="cuda", memory_gb=16.0, **base_kwargs).tier == "standard"
    assert compute_hardware_limits(accelerator="cuda", memory_gb=16.1, **base_kwargs).tier == "ultra"

    assert compute_hardware_limits(accelerator="cpu", memory_gb=8.0, **base_kwargs).max_safe_ref_sec == 12.0
    assert compute_hardware_limits(accelerator="cpu", memory_gb=8.1, **base_kwargs).max_safe_ref_sec == 15.0
    assert compute_hardware_limits(accelerator="cpu", memory_gb=20.0, **base_kwargs).max_safe_ref_sec == 15.0
    assert compute_hardware_limits(accelerator="cpu", memory_gb=20.1, **base_kwargs).max_safe_ref_sec > 15.0

    overridden = compute_hardware_limits(
        accelerator="mps",
        memory_gb=16.0,
        max_ref_override=14.5,
        **base_kwargs,
    )
    assert overridden.max_safe_ref_sec == 14.5

    # Exact sub-limit clip boundary: <= 12.5s returns [] (untouched), > 12.5s splits into 2 non-overlapping clips
    segs = [
        {"text": "First", "start_sec": 0.0, "end_sec": 6.0},
        {"text": "sentence.", "start_sec": 6.0, "end_sec": 6.32},
        {"text": "Second", "start_sec": 6.40, "end_sec": 12.0},
        {"text": "part.", "start_sec": 12.0, "end_sec": 12.5},
    ]
    exact_clips = partition_speech_clips(segs, 12.5, sub_limit_sec=12.5)
    assert exact_clips == []

    over_clips = partition_speech_clips(segs, 12.6, sub_limit_sec=12.5)
    assert len(over_clips) == 2
    assert 6.32 < over_clips[1]["start_sec"] < 6.40
    assert sum(1 for c in over_clips if c["is_primary"]) == 1
    for c in over_clips:
        assert c["duration_sec"] == round(c["end_sec"] - c["start_sec"], 3)
        assert c["end_sec"] <= 12.6

    # Remainder lookahead avoids stranding a < 3.0s unpunctuated tail by choosing an earlier clean split
    lookahead_segs = [
        {"text": "First.", "start_sec": 0.2, "end_sec": 5.5},
        {"text": "Second.", "start_sec": 5.6, "end_sec": 9.2},
        {"text": "tail", "start_sec": 9.5, "end_sec": 11.5},
    ]
    balanced = partition_speech_clips(lookahead_segs, 13.5, sub_limit_sec=12.5, min_clip_sec=3.0)
    assert len(balanced) == 2
    assert balanced[0]["start_sec"] < 0.2
    assert balanced[0]["text"] == "First."
    assert balanced[1]["text"] == "Second. tail"

    # Trailing micro-remainder coalesces cleanly rather than stranding a < 1.8s fragment
    trailing_segs = [
        {"text": "Alpha.", "start_sec": 0.0, "end_sec": 6.2},
        {"text": "Beta", "start_sec": 6.5, "end_sec": 13.0},
        {"text": "end.", "start_sec": 13.1, "end_sec": 13.8},
    ]
    coalesced = partition_speech_clips(trailing_segs, 14.0, sub_limit_sec=12.5, min_clip_sec=1.8)
    assert len(coalesced) == 2
    assert all(c["duration_sec"] >= 1.8 for c in coalesced)

    # Fallback splitter when no word timestamps are available marks exactly one primary clip
    fb_clips = partition_speech_clips(
        [],
        20.0,
        sub_limit_sec=12.5,
        full_text="One steady sentence leads the way. Another clear thought follows right behind.",
    )
    assert len(fb_clips) >= 2
    assert sum(1 for c in fb_clips if c["is_primary"]) == 1

    # Waveform peak duration & sparse-sample bin handling (num_bins > total_samples)
    wav_1p5 = tmp_path / "wave_1p5.wav"
    _write_wav(wav_1p5, duration_sec=1.5)
    peaks_1p5 = compute_waveform_peaks(wav_1p5, num_bins=64)
    assert peaks_1p5["duration_sec"] == pytest.approx(1.5, abs=0.01)

    tiny_wav = tmp_path / "tiny_20samples.wav"
    sf.write(str(tiny_wav), np.full(20, 0.5, dtype=np.float32), 24000, subtype="PCM_16")
    tiny_peaks = compute_waveform_peaks(tiny_wav, num_bins=80)
    assert tiny_peaks["peaks"][0] == pytest.approx(1.0, abs=0.02)
    assert sum(1 for p in tiny_peaks["peaks"] if p > 0.9) >= 20

    # Reference duration validation exact boundary + zero-frame rejection
    zero_wav = tmp_path / "zero.wav"
    sf.write(str(zero_wav), np.zeros(0, dtype=np.float32), 24000, subtype="PCM_16")
    with pytest.raises(ValueError, match="zero duration"):
        validate_reference_duration(zero_wav, max_sec=10.0)

    wav_2s = tmp_path / "exact_2s.wav"
    _write_wav(wav_2s, duration_sec=2.0)
    assert validate_reference_duration(wav_2s, max_sec=2.0) == pytest.approx(2.0, abs=0.02)
    with pytest.raises(ValueError, match="too long"):
        validate_reference_duration(wav_2s, max_sec=1.95)

    # EditRegion exact boundary validation
    with pytest.raises(ValueError, match="must be greater"):
        validate_edit_regions([EditRegion(start_sec=1.0, end_sec=1.0)], 2.0)
    assert len(validate_edit_regions([EditRegion(start_sec=0.5, end_sec=2.0)], 2.0)) == 1
    with pytest.raises(ValueError, match="exceeds"):
        validate_edit_regions([EditRegion(start_sec=0.5, end_sec=2.10)], 2.0)

    # LoRALinear scaling math (alpha / rank) and scale == 0 bypass
    base_lin = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        base_lin.weight.zero_()
    lora_lin = LoRALinear(base_lin, rank=2, alpha=6.0, dropout=0.0, scale=1.0)
    with torch.no_grad():
        lora_lin.lora_A.fill_(1.0)
        lora_lin.lora_B.fill_(1.0)
    x = torch.ones(1, 4, dtype=torch.float32)
    # x @ A^T -> [4, 4] (rank=2 => [1, 2] of 4.0); @ B^T -> [1, 4] of 8.0; * (alpha/rank = 3.0) => 24.0
    y = lora_lin(x)
    assert torch.allclose(y, torch.full((1, 4), 24.0))
    lora_lin.scale = 0.0
    assert torch.allclose(lora_lin(x), torch.zeros((1, 4)))

    # inject_lora freezes base weights while leaving LoRA matrices trainable
    class _ToyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(4, 4)
            self.ff = nn.Linear(4, 4)

    toy = _ToyAttn()
    inject_lora(toy, rank=2, alpha=4.0)
    for pname, param in toy.named_parameters():
        if "lora_" in pname:
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False

    # split_voice_into_clips marks voice enhanced=True, preserves exact snippet window bounds, and drops micro-fragments
    split_store = StudioStore(data_dir=tmp_path / "split_mut_store", bootstrap=False)
    long_wav = tmp_path / "long_15s.wav"
    sr_long = 24000
    t_long = np.linspace(0.0, 15.0, int(15.0 * sr_long), endpoint=False, dtype=np.float32)
    samples_long = (0.2 * np.sin(2.0 * np.pi * 220.0 * t_long)).astype(np.float32)
    # Insert 0.8s of digital silence at the start of the secondary snippet [6.6, 12.0]
    samples_long[int(6.6 * sr_long) : int(7.4 * sr_long)] = 0.0
    sf.write(str(long_wav), samples_long, sr_long, subtype="PCM_16")
    created_v = split_store.create_voice_from_file(
        name="SplitCheck",
        ref_text="Full transcript",
        source_audio_path=long_wav,
    )
    updated_v, added_snips = split_store.split_voice_into_clips(
        created_v["id"],
        [
            {"start_sec": 0.0, "end_sec": 6.5, "text": "Primary clean clip.", "is_primary": True},
            {"start_sec": 6.6, "end_sec": 12.0, "text": "Secondary clean clip.", "is_primary": False},
            {"start_sec": 12.1, "end_sec": 12.4, "text": "Too tiny.", "is_primary": False},
        ],
        apply_dsp=False,
    )
    assert updated_v["enhanced"] is True
    assert len(added_snips) == 1
    assert added_snips[0]["text"] == "Secondary clean clip."
    assert added_snips[0]["duration_sec"] == pytest.approx(5.4, abs=0.05)

    # JobManager.cancel_job distinguishes running jobs from already-completed jobs
    import threading

    from voice_monologue.server import JobManager

    run_gate = threading.Event()
    run_started = threading.Event()
    jm = JobManager(VoiceEngine(idle_timeout_seconds=0.0))
    try:
        done_job = jm.submit("generate", {}, lambda _cb: {"done": True})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cur = jm.get_job(done_job["id"])
            if cur and cur["status"] == "completed":
                break
            time.sleep(0.02)
        completed_after_cancel = jm.cancel_job(done_job["id"])
        assert completed_after_cancel is not None
        assert completed_after_cancel["status"] == "completed"
        assert completed_after_cancel["message"] == "Completed"

        running_job = jm.submit("lora_train", {}, lambda _cb: (run_started.set(), run_gate.wait(2.0)))
        assert run_started.wait(1.0)
        cancelling = jm.cancel_job(running_job["id"])
        assert cancelling is not None
        assert cancelling["message"] == "Cancelling after current step..."
    finally:
        run_gate.set()
        jm.stop()


def test_mutation_sandbox_excludes_all_personal_audio(tmp_path: Path) -> None:
    import importlib.util
    import sys

    from voice_monologue.engine import PROJECT_ROOT

    script_path = PROJECT_ROOT / "scripts" / "run_mutation_tests.py"
    if not script_path.is_file():
        return
    spec = importlib.util.spec_from_file_location("run_mutation_tests", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    sandbox = tmp_path / "sandbox"
    mod.prepare_clean_sandbox(sandbox)
    assert not (sandbox / "my_voice.wav").exists()
    assert not (sandbox / "studio_data").exists()
    assert list(sandbox.rglob("*.wav")) == []

    # Injecting a forbidden wav into the sandbox must immediately trigger the privacy guard
    rogue = sandbox / "my_voice.wav"
    rogue.write_bytes(b"RIFF")
    with pytest.raises(RuntimeError, match="Forbidden audio"):
        mod.assert_no_personal_audio_in_sandbox(sandbox)


def test_spa_static_router_blocks_sibling_prefix_path_traversal(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html>Voice Studio SPA</html>", encoding="utf-8")
    (dist_dir / "favicon.svg").write_text("<svg>icon</svg>", encoding="utf-8")

    # Sibling file and sibling directory sharing the 'dist' string prefix outside dist_dir
    sibling_file = tmp_path / "dist_secret.txt"
    sibling_file.write_text("TOP_SECRET_SIBLING_FILE", encoding="utf-8")
    sibling_dir = tmp_path / "dist_backup"
    sibling_dir.mkdir()
    (sibling_dir / "env.txt").write_text("TOP_SECRET_SIBLING_DIR", encoding="utf-8")

    store = StudioStore(data_dir=tmp_path / "studio_data", bootstrap=False)
    app = create_app(store=store, engine=FakeVoiceEngine(), frontend_dist=dist_dir)

    with TestClient(app) as client:
        ok_asset = client.get("/favicon.svg")
        assert ok_asset.status_code == 200
        assert ok_asset.text == "<svg>icon</svg>"

        spa_route = client.get("/library/voices")
        assert spa_route.status_code == 200
        assert spa_route.text == "<html>Voice Studio SPA</html>"

        missing_api = client.get("/api/nonexistent")
        assert missing_api.status_code == 404

        for attack_path in (
            "/%2e%2e/dist_secret.txt",
            "/%2e%2e/dist_backup/env.txt",
            "/..%2fdist_secret.txt",
            "/..%2fdist_backup%2fenv.txt",
        ):
            res = client.get(attack_path)
            assert "TOP_SECRET" not in res.text
            assert res.text == "<html>Voice Studio SPA</html>"


def test_lora_safetensors_serialization_and_legacy_pt_fallback(tmp_path: Path) -> None:
    import torch
    from torch import nn

    from voice_monologue.lora import extract_lora_state_dict

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(8, 8)
            self.to_v = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.to_q(x) + self.to_v(x)

    torch.manual_seed(7)
    x = torch.randn(2, 8)
    model = _ToyBlock()
    inject_lora(model, rank=4, alpha=8.0, dropout=0.0)
    with torch.no_grad():
        model.to_q.lora_B.fill_(0.5)
    expected = model(x).detach().clone()

    meta = {"rank": 4, "alpha": 8.0, "target_suffixes": ["to_q", "to_v"], "steps": 5}
    st_ckpt = tmp_path / "adapter_v2.pt"
    save_lora_checkpoint(st_ckpt, model, meta)

    # Confirm pickle-free safetensors wire format (does not start with ZIP 'PK' header)
    assert st_ckpt.read_bytes()[:2] != b"PK"

    # Also verify legacy v1 torch.save checkpoint continues to load cleanly
    legacy_ckpt = tmp_path / "adapter_legacy_v1.pt"
    torch.save(
        {
            "format": "voice_studio_f5_lora_v1",
            "meta": meta,
            "state_dict": extract_lora_state_dict(model),
        },
        str(legacy_ckpt),
    )

    remove_lora(model)
    apply_lora_checkpoint(model, st_ckpt, scale=1.0)
    assert torch.allclose(model(x), expected, atol=1e-5)

    remove_lora(model)
    apply_lora_checkpoint(model, legacy_ckpt, scale=1.0)
    assert torch.allclose(model(x), expected, atol=1e-5)

    corrupt_ckpt = tmp_path / "corrupt.pt"
    corrupt_ckpt.write_bytes(b"not-a-valid-safetensors-or-zip")
    remove_lora(model)
    with pytest.raises(ValueError, match="Invalid LoRA checkpoint format"):
        apply_lora_checkpoint(model, corrupt_ckpt)


def test_static_ast_guard_forbids_torchaudio_io_torchcodec_and_unsafe_f5_wrappers() -> None:
    """Prevent future regressions where voice_monologue or imported f5_tts helpers call torchaudio.load/save/info."""
    import ast
    import inspect
    import textwrap

    from f5_tts.infer import utils_infer

    from voice_monologue.engine import PROJECT_ROOT

    src_dir = PROJECT_ROOT / "src" / "voice_monologue"
    py_files = sorted(src_dir.rglob("*.py"))
    assert py_files, "Expected Python source files in src/voice_monologue"

    forbidden_torchaudio_attrs = {"load", "save", "info", "load_with_torchcodec", "save_with_torchcodec"}

    for py_file in py_files:
        rel = py_file.relative_to(PROJECT_ROOT)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torchcodec"), (
                        f"{rel}:{node.lineno} imports torchcodec ({alias.name}), which requires external FFmpeg dylibs"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torchcodec"), (
                    f"{rel}:{node.lineno} imports from torchcodec ({mod}), which requires external FFmpeg dylibs"
                )
                imported_names = {alias.name for alias in node.names}
                assert "infer_process" not in imported_names, (
                    f"{rel}:{node.lineno} imports infer_process (which calls torchaudio.load -> libtorchcodec); "
                    "decode via soundfile and call infer_batch_process instead"
                )
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id == "torchaudio":
                    assert node.attr not in forbidden_torchaudio_attrs, (
                        f"{rel}:{node.lineno} accesses torchaudio.{node.attr}, which invokes libtorchcodec in "
                        "torchaudio >= 2.9; use soundfile (sf.read / sf.write / sf.info) instead"
                    )
                if node.attr == "infer_process":
                    raise AssertionError(
                        f"{rel}:{node.lineno} references infer_process, which calls torchaudio.load -> libtorchcodec"
                    )
                if (
                    node.attr == "infer"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in {"tts", "_tts"}
                ):
                    raise AssertionError(
                        f"{rel}:{node.lineno} calls {node.value.id}.infer(), which delegates to infer_process / "
                        "torchaudio.load -> libtorchcodec"
                    )

    # Audit upstream f5_tts helper functions used by voice_monologue so an f5-tts package upgrade
    # that introduces torchaudio.load/save/torchcodec inside them is caught immediately in CI.
    for fn in (
        utils_infer.chunk_text,
        utils_infer.infer_batch_process,
        utils_infer.remove_silence_for_generated_wav,
    ):
        fn_src = textwrap.dedent(inspect.getsource(fn))
        fn_tree = ast.parse(fn_src, filename=fn.__name__)
        for node in ast.walk(fn_tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torchaudio":
                assert node.attr not in forbidden_torchaudio_attrs, (
                    f"Upstream f5_tts.{fn.__name__} now calls torchaudio.{node.attr}; "
                    "replace or wrap it with soundfile to avoid libtorchcodec failures"
                )


def test_e2e_real_f5_cfm_dit_pipeline_and_api_without_torchcodec_or_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real FastAPI jobs + VoiceEngine + F5-TTS CFM/DiT/MelSpec with torchcodec & FFmpeg blocked."""
    import sys
    import types

    import torch
    import torchaudio
    from f5_tts.model import CFM, DiT

    # 1. Poison torchaudio I/O entrypoints, block torchcodec imports, and hide Homebrew FFmpeg from PATH
    def _forbidden_torchcodec(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("Could not load libtorchcodec: forbidden in Voice Studio audio I/O")

    monkeypatch.setattr(torchaudio, "load", _forbidden_torchcodec)
    monkeypatch.setattr(torchaudio, "save", _forbidden_torchcodec)
    if hasattr(torchaudio, "info"):
        monkeypatch.setattr(torchaudio, "info", _forbidden_torchcodec)
    monkeypatch.setitem(sys.modules, "torchcodec", None)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    # 2. Construct a real miniature F5-TTS CFM + DiT + MelSpec (24 kHz, 100 mel bins) on CPU
    vocab_chars = list(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!'-:")
    vocab_char_map = {ch: idx for idx, ch in enumerate(vocab_chars)}
    torch.manual_seed(11)
    tiny_dit = DiT(
        dim=32,
        depth=1,
        heads=2,
        dim_head=16,
        ff_mult=1,
        mel_dim=100,
        text_num_embeds=len(vocab_char_map) + 1,
        conv_layers=0,
    )
    tiny_cfm = CFM(
        transformer=tiny_dit,
        vocab_char_map=vocab_char_map,
    ).eval()

    class _MiniVocos:
        def decode(self, mel: torch.Tensor) -> torch.Tensor:
            frames = int(mel.shape[-1])
            samples = max(256, frames * 256)
            t = torch.linspace(0.0, 1.0, samples, dtype=torch.float32)
            return (0.15 * torch.sin(2.0 * torch.pi * 220.0 * t)).unsqueeze(0)

    real_engine = VoiceEngine(device="cpu")
    real_engine._tts = types.SimpleNamespace(
        ema_model=tiny_cfm,
        vocoder=_MiniVocos(),
        mel_spec_type="vocos",
        target_sample_rate=24000,
        device=torch.device("cpu"),
        seed=0,
    )
    real_engine._loaded_device = "cpu"

    # 3. Verify direct VoiceEngine.synthesize on an unnormalized 48 kHz STEREO reference WAV + multi-chunk crossfade
    stereo_ref = tmp_path / "stereo_48k.wav"
    t_stereo = np.linspace(0.0, 2.2, int(2.2 * 48000), endpoint=False, dtype=np.float32)
    stereo_samples = np.column_stack(
        [0.2 * np.sin(2.0 * np.pi * 220.0 * t_stereo), 0.2 * np.cos(2.0 * np.pi * 330.0 * t_stereo)]
    )
    sf.write(str(stereo_ref), stereo_samples, 48000, subtype="PCM_16")

    direct_out = tmp_path / "direct_synth.wav"
    wav, sr, seed_used = real_engine.synthesize(
        stereo_ref,
        "Short reference clip.",
        "First sentence in batch one. Second sentence triggers multi-chunk crossfading cleanly.",
        seed=77,
        nfe_step=2,
        remove_silence=True,
        file_wave=direct_out,
    )
    assert sr == 24000
    assert seed_used == 77
    assert wav.ndim == 1 and len(wav) > 0
    assert direct_out.is_file()

    # 4. Run full FastAPI HTTP workflow wired to the REAL VoiceEngine:
    #    Upload 44.1 kHz stereo voice -> Train RL-LoRA -> Generate with LoRA -> Word Fine-Tune
    store = StudioStore(data_dir=tmp_path / "studio_data", bootstrap=False)
    app = create_app(store=store, engine=real_engine)

    upload_buf = io.BytesIO()
    t_up = np.linspace(0.0, 2.4, int(2.4 * 44100), endpoint=False, dtype=np.float32)
    up_stereo = np.column_stack([0.22 * np.sin(2.0 * np.pi * 240.0 * t_up), 0.22 * np.sin(2.0 * np.pi * 240.0 * t_up)])
    sf.write(upload_buf, up_stereo, 44100, format="WAV", subtype="PCM_16")

    with TestClient(app) as client:
        create_res = client.post(
            "/api/voices",
            data={
                "name": "No-TorchCodec E2E Voice",
                "ref_text": "Testing end to end voice profile.",
                "description": "Regression guard against libtorchcodec",
                "enhance": "false",
                "auto_transcribe": "false",
            },
            files={"audio": ("stereo_44k.wav", upload_buf.getvalue(), "audio/wav")},
        )
        assert create_res.status_code == 201, create_res.text
        voice_id = create_res.json()["voice"]["id"]

        # Train RL-LoRA adapter through the real background job queue
        lora_res = client.post(
            f"/api/voices/{voice_id}/train-lora",
            json={"rank": 4, "steps": 10, "learning_rate": 1e-4, "use_rl": True, "kl_beta": 0.04},
        )
        assert lora_res.status_code == 202, lora_res.text
        lora_job = _wait_job(client, lora_res.json()["job"]["id"], timeout=15.0)
        assert lora_job["status"] == "completed", f"RL-LoRA job failed: {lora_job}"

        # Generate speech through POST /api/generate with active LoRA hot-swap & silence trimming
        gen_res = client.post(
            "/api/generate",
            json={
                "voice_id": voice_id,
                "text": "Hello from real F5-TTS synthesis without torchcodec.",
                "nfe_step": 8,
                "cfg_strength": 2.0,
                "speed": 1.0,
                "seed": 99,
                "remove_silence": True,
                "use_lora": True,
                "lora_scale": 1.0,
            },
        )
        assert gen_res.status_code == 202, gen_res.text
        gen_job = _wait_job(client, gen_res.json()["job"]["id"], timeout=15.0)
        assert gen_job["status"] == "completed", f"Generate job failed: {gen_job}"
        take_id = gen_job["result"]["take"]["id"]

        audio_res = client.get(f"/api/takes/{take_id}/audio")
        assert audio_res.status_code == 200
        decoded_take, take_sr = sf.read(io.BytesIO(audio_res.content), dtype="float32")
        assert take_sr == 24000 and len(decoded_take) > 0

        # Run surgical word fine-tuning through POST /api/takes/{take_id}/edit on the generated take
        ft_res = client.post(
            f"/api/takes/{take_id}/edit",
            json={
                "target_text": "Hello from real F5-TTS synthesis without ffmpeg.",
                "regions": [{"start_sec": 0.1, "end_sec": 0.35}],
                "nfe_step": 8,
                "cfg_strength": 2.0,
                "seed": 101,
            },
        )
        assert ft_res.status_code == 202, ft_res.text
        ft_job = _wait_job(client, ft_res.json()["job"]["id"], timeout=15.0)
        assert ft_job["status"] == "completed", f"Fine-tune job failed: {ft_job}"


def test_wheel_packaging_paths_and_github_cicd_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import zipfile

    from voice_monologue import engine as engine_mod
    from voice_monologue import store as store_mod
    from voice_monologue.server import resolve_frontend_dist
    from voice_monologue.store import resolve_default_data_dir

    repo_root = engine_mod.PROJECT_ROOT

    # 1. Data directory resolution across repo checkout, env override, and installed wheel modes
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    (fake_repo / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    monkeypatch.delenv("VOICE_STUDIO_DATA_DIR", raising=False)
    assert resolve_default_data_dir(project_root=fake_repo) == fake_repo / "studio_data"

    explicit_ws = tmp_path / "ws"
    assert resolve_default_data_dir(workspace_root=explicit_ws, project_root=fake_repo) == explicit_ws / "studio_data"

    installed_site = tmp_path / "site_packages_parent"
    installed_site.mkdir()
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    monkeypatch.setattr(store_mod.platform, "system", lambda: "Darwin")
    assert resolve_default_data_dir(project_root=installed_site) == (
        fake_home / "Library" / "Application Support" / "VoiceStudio"
    )

    monkeypatch.setattr(store_mod.platform, "system", lambda: "Linux")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert resolve_default_data_dir(project_root=installed_site) == fake_home / ".local" / "share" / "voice-studio"

    monkeypatch.setenv("VOICE_STUDIO_DATA_DIR", str(tmp_path / "custom_data"))
    assert resolve_default_data_dir(project_root=installed_site) == tmp_path / "custom_data"

    # 2. Frontend static asset fallback from repo frontend/dist to packaged voice_monologue/static
    pkg_static = tmp_path / "pkg_static"
    pkg_static.mkdir()
    (pkg_static / "index.html").write_text("<html>packaged</html>", encoding="utf-8")
    assert resolve_frontend_dist(project_root=installed_site, package_static_dir=pkg_static) == pkg_static

    repo_dist = installed_site / "frontend" / "dist"
    repo_dist.mkdir(parents=True)
    (repo_dist / "index.html").write_text("<html>repo</html>", encoding="utf-8")
    assert resolve_frontend_dist(project_root=installed_site, package_static_dir=pkg_static) == repo_dist

    # 3. Verify scripts/bundle_frontend.py and scripts/extract_release_notes.py helpers
    bundle_spec = importlib.util.spec_from_file_location("bundle_frontend", repo_root / "scripts" / "bundle_frontend.py")
    assert bundle_spec and bundle_spec.loader
    bundle_mod = importlib.util.module_from_spec(bundle_spec)
    bundle_spec.loader.exec_module(bundle_mod)

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    good_whl = wheel_dir / "voice_monologue-0.3.1-py3-none-any.whl"
    with zipfile.ZipFile(good_whl, "w") as zf:
        zf.writestr("voice_monologue/static/index.html", "<html></html>")
        zf.writestr("voice_monologue/native/apple_transcribe.swift", "// swift")
    assert bundle_mod.verify_built_wheels(wheel_dir) == [good_whl]

    notes_spec = importlib.util.spec_from_file_location(
        "extract_release_notes",
        repo_root / "scripts" / "extract_release_notes.py",
    )
    assert notes_spec and notes_spec.loader
    notes_mod = importlib.util.module_from_spec(notes_spec)
    notes_spec.loader.exec_module(notes_mod)

    sample_changelog = tmp_path / "CHANGELOG.md"
    sample_changelog.write_text(
        "# Changelog\n\n## [0.3.1] - 2026-12-16\n\n### Fixed\n- Pure soundfile synthesis.\n\n## [0.3.0] - 2026-12-15\n- Prior.\n",
        encoding="utf-8",
    )
    rendered_notes = notes_mod.extract_release_notes("v0.3.1", changelog_path=sample_changelog)
    assert "Pure soundfile synthesis." in rendered_notes
    assert "Prior." not in rendered_notes
    assert "voice_monologue-0.3.1-py3-none-any.whl" in rendered_notes

    # 4. Validate GitHub-native CI/CD & Dependabot configuration files
    cicd_files = {
        ".github/dependabot.yml": ("package-ecosystem: \"uv\"", "package-ecosystem: \"npm\"", "github-actions"),
        ".github/workflows/ci.yml": ("actions/dependency-review-action@v4", "astral-sh/setup-uv@v5", "pytest"),
        ".github/workflows/codeql.yml": ("github/codeql-action/init@v3", "github/codeql-action/analyze@v3"),
        ".github/workflows/release.yml": ("gh release create", "extract_release_notes.py", "verify-wheels"),
    }
    for rel_path, expected_tokens in cicd_files.items():
        cfg_path = repo_root / rel_path
        assert cfg_path.is_file(), f"Missing CI/CD configuration: {rel_path}"
        raw = cfg_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Found forbidden em dash in {rel_path}"
        for token in expected_tokens:
            assert token in raw, f"Expected {token!r} in {rel_path}"
