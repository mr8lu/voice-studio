import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type {
  EditRegion,
  RecordingPrompt,
  StudioJob,
  VoiceProfile,
  WaveformData,
} from "../types";
import { WavRecorder } from "../wavRecorder";
import { WaveformEditor, formatSec } from "./WaveformEditor";

type EnhancerTab = "dsp" | "snippets" | "lora";

const MIN_LORA_CLIP_SEC = 1.0;
const MAX_LORA_CLIP_SEC = 12.5;

function readAudioFileDuration(file: Blob): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const audio = new Audio();
    const cleanup = () => {
      URL.revokeObjectURL(url);
      audio.src = "";
    };
    audio.preload = "metadata";
    audio.onloadedmetadata = () => {
      const dur = Number.isFinite(audio.duration) ? audio.duration : null;
      cleanup();
      resolve(dur);
    };
    audio.onerror = () => {
      cleanup();
      resolve(null);
    };
    audio.src = url;
  });
}

interface VoiceEnhancerDrawerProps {
  voice: VoiceProfile;
  prompts: RecordingPrompt[];
  activeJobs: StudioJob[];
  isBusy: boolean;
  onClose: () => void;
  onRefresh: () => Promise<void>;
  onJobCreated: (job: StudioJob) => void;
  onError: (msg: string) => void;
}

export function VoiceEnhancerDrawer({
  voice,
  prompts,
  activeJobs,
  isBusy,
  onClose,
  onRefresh,
  onJobCreated,
  onError,
}: VoiceEnhancerDrawerProps) {
  const [tab, setTab] = useState<EnhancerTab>("dsp");
  const [notice, setNotice] = useState<string | null>(null);
  const [audioBust, setAudioBust] = useState<string>(() => voice.updated_at);

  // Waveform & A/B preview state
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [abMode, setAbMode] = useState<"enhanced" | "original">("enhanced");
  const [cropRegion, setCropRegion] = useState<EditRegion | null>(null);

  // DSP controls
  const [highpassHz, setHighpassHz] = useState<number>(80);
  const [denoiseStrength, setDenoiseStrength] = useState<number>(0.35);
  const [trimSilence, setTrimSilence] = useState<boolean>(true);
  const [targetRms, setTargetRms] = useState<number>(0.09);
  const [fromOriginal, setFromOriginal] = useState<boolean>(Boolean(voice.original_audio_filename));
  const [refTextDraft, setRefTextDraft] = useState<string>(voice.ref_text);
  const [applyingDsp, setApplyingDsp] = useState<boolean>(false);

  // Multi-Snippet Bank state
  const [selectedSnippetIds, setSelectedSnippetIds] = useState<string[]>(() =>
    voice.snippets.map((s) => s.id),
  );
  const [mergeIncludePrimary, setMergeIncludePrimary] = useState<boolean>(false);
  const [mergePauseSec, setMergePauseSec] = useState<number>(0.25);
  const [merging, setMerging] = useState<boolean>(false);

  // Add snippet state (record or drag-and-drop .m4a/audio)
  const [snippetMode, setSnippetMode] = useState<"upload" | "record">("upload");
  const [snippetLabel, setSnippetLabel] = useState<string>("");
  const [snippetText, setSnippetText] = useState<string>(prompts[1]?.text ?? prompts[0]?.text ?? "");
  const [snippetFile, setSnippetFile] = useState<File | null>(null);
  const [snippetFileDuration, setSnippetFileDuration] = useState<number | null>(null);
  const [snippetDragOver, setSnippetDragOver] = useState<boolean>(false);
  const [uploadingSnippet, setUploadingSnippet] = useState<boolean>(false);
  const snippetInputRef = useRef<HTMLInputElement | null>(null);

  // Snippet recorder state
  const recorderRef = useRef<WavRecorder | null>(null);
  const [recording, setRecording] = useState<boolean>(false);
  const [recLevel, setRecLevel] = useState<number>(0);
  const [recElapsed, setRecElapsed] = useState<number>(0);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedDuration, setRecordedDuration] = useState<number | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);

  // LoRA training state
  const [loraPreset, setLoraPreset] = useState<"quick" | "balanced" | "deep">("balanced");
  const [loraRank, setLoraRank] = useState<number>(8);
  const [loraSteps, setLoraSteps] = useState<number>(80);
  const [loraLr, setLoraLr] = useState<number>(0.00015);
  const [loraIncludePrimary, setLoraIncludePrimary] = useState<boolean>(true);
  const [loraScaleDraft, setLoraScaleDraft] = useState<number>(voice.lora_adapter?.scale ?? 1.0);
  const [savingLoraConfig, setSavingLoraConfig] = useState<boolean>(false);

  const activeLoraJob = useMemo(
    () =>
      activeJobs.find(
        (j) => j.kind === "lora_train" && String(j.meta?.voice_id ?? "") === voice.id,
      ) ?? null,
    [activeJobs, voice.id],
  );

  // Sync draft fields when voice profile updates
  useEffect(() => {
    setRefTextDraft(voice.ref_text);
    setAudioBust(voice.updated_at);
    setFromOriginal(Boolean(voice.original_audio_filename));
    if (voice.lora_adapter) {
      setLoraScaleDraft(voice.lora_adapter.scale);
    }
    setSelectedSnippetIds((prev) => {
      const valid = new Set(voice.snippets.map((s) => s.id));
      const kept = prev.filter((id) => valid.has(id));
      return kept.length > 0 ? kept : voice.snippets.map((s) => s.id);
    });
  }, [voice]);

  // Fetch waveform whenever voice audio updates
  useEffect(() => {
    let alive = true;
    void api
      .voiceWaveform(voice.id, 220)
      .then((wf) => {
        if (alive) setWaveform(wf);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [voice.id, voice.updated_at, voice.duration_sec]);

  // Escape key closes drawer
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  useEffect(() => {
    return () => {
      if (recordedUrl) URL.revokeObjectURL(recordedUrl);
    };
  }, [recordedUrl]);

  useEffect(() => {
    if (!snippetFile) {
      setSnippetFileDuration(null);
      return;
    }
    let alive = true;
    void readAudioFileDuration(snippetFile).then((dur) => {
      if (alive) setSnippetFileDuration(dur);
    });
    return () => {
      alive = false;
    };
  }, [snippetFile]);

  // Duration quality readout
  const selectedDuration = cropRegion
    ? Math.max(0, cropRegion.end_sec - cropRegion.start_sec)
    : voice.duration_sec;

  const durationQuality = useMemo(() => {
    if (selectedDuration >= 6.0 && selectedDuration <= 12.0) {
      return {
        tone: "tag-success",
        label: `Ideal 6-12s sweet spot (${formatSec(selectedDuration)})`,
      };
    }
    if (selectedDuration < 6.0) {
      return {
        tone: "tag-warning",
        label: `Short (${formatSec(selectedDuration)}) - ideal is 6-12s; add snippets or merge`,
      };
    }
    return {
      tone: "tag-warning",
      label: `Long (${formatSec(selectedDuration)}) - crop to 6-12s for LoRA & best cloning`,
    };
  }, [selectedDuration]);

  // Total collected audio and length validation for LoRA training
  const totalTrainingSec = useMemo(() => {
    const snippetsSum = voice.snippets.reduce((acc, s) => acc + s.duration_sec, 0);
    return (loraIncludePrimary ? voice.duration_sec : 0) + snippetsSum;
  }, [voice.duration_sec, voice.snippets, loraIncludePrimary]);

  const totalTrainingClips = (loraIncludePrimary ? 1 : 0) + voice.snippets.length;

  const oversizedTrainingClips = useMemo(() => {
    const bad: { label: string; duration: number; isPrimary: boolean }[] = [];
    if (loraIncludePrimary && voice.duration_sec > MAX_LORA_CLIP_SEC) {
      bad.push({ label: "Primary reference clip", duration: voice.duration_sec, isPrimary: true });
    }
    for (const s of voice.snippets) {
      if (s.duration_sec > MAX_LORA_CLIP_SEC) {
        bad.push({ label: `Snippet "${s.label}"`, duration: s.duration_sec, isPrimary: false });
      }
    }
    return bad;
  }, [loraIncludePrimary, voice.duration_sec, voice.snippets]);

  const activeSnippetDraftDuration = snippetMode === "record" ? recordedDuration : snippetFileDuration;
  const snippetDraftTooLong =
    activeSnippetDraftDuration !== null && activeSnippetDraftDuration > MAX_LORA_CLIP_SEC;
  const snippetDraftTooShort =
    activeSnippetDraftDuration !== null && activeSnippetDraftDuration < MIN_LORA_CLIP_SEC;

  const handleApplyDsp = async () => {
    setApplyingDsp(true);
    setNotice(null);
    try {
      const payload: Parameters<typeof api.enhanceVoiceAudio>[1] = {
        start_sec: cropRegion ? cropRegion.start_sec : null,
        end_sec: cropRegion ? cropRegion.end_sec : null,
        highpass_hz: highpassHz,
        denoise_strength: denoiseStrength,
        trim_silence: trimSilence,
        target_rms: targetRms,
        from_original: Boolean(voice.original_audio_filename) && fromOriginal && !cropRegion,
        new_ref_text: refTextDraft.trim() !== voice.ref_text ? refTextDraft.trim() : null,
      };
      await api.enhanceVoiceAudio(voice.id, payload);
      setCropRegion(null);
      setAbMode("enhanced");
      setAudioBust(String(Date.now()));
      setNotice("Reference audio cleaned and updated. Toggle Original vs Enhanced to A/B compare.");
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to enhance voice audio.");
    } finally {
      setApplyingDsp(false);
    }
  };

  const handleRevertAudio = async () => {
    setApplyingDsp(true);
    setNotice(null);
    try {
      await api.revertVoiceAudio(voice.id);
      setCropRegion(null);
      setAbMode("enhanced");
      setAudioBust(String(Date.now()));
      setNotice("Restored original backup recording.");
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to revert voice audio.");
    } finally {
      setApplyingDsp(false);
    }
  };

  // Snippet Recorder helpers
  const startSnippetRecording = async () => {
    try {
      if (recordedUrl) {
        URL.revokeObjectURL(recordedUrl);
        setRecordedUrl(null);
      }
      setRecordedBlob(null);
      const rec = new WavRecorder();
      recorderRef.current = rec;
      await rec.start((level, elapsed) => {
        setRecLevel(level);
        setRecElapsed(elapsed);
      });
      setRecording(true);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Could not access microphone.");
    }
  };

  const stopSnippetRecording = async () => {
    const rec = recorderRef.current;
    if (!rec) return;
    try {
      const { blob, durationSec } = await rec.stop();
      setRecording(false);
      setRecLevel(0);
      setRecordedBlob(blob);
      setRecordedDuration(durationSec);
      setRecordedUrl(URL.createObjectURL(blob));
    } catch (err) {
      onError(err instanceof Error ? err.message : "Could not stop recording.");
    }
  };

  const handleAddSnippet = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanText = snippetText.trim();
    if (!cleanText) {
      onError("Enter the exact spoken transcript for this snippet.");
      return;
    }
    const payloadFile =
      snippetMode === "record"
        ? recordedBlob
          ? new File([recordedBlob], `snippet_${Date.now()}.wav`, { type: "audio/wav" })
          : null
        : snippetFile;
    if (!payloadFile) {
      onError(snippetMode === "record" ? "Record a clip first." : "Drop or select an audio file (.m4a, .wav, etc.).");
      return;
    }
    if (snippetDraftTooLong && activeSnippetDraftDuration !== null) {
      onError(
        `Clip is ${formatSec(activeSnippetDraftDuration)}. Keep snippets <= ${MAX_LORA_CLIP_SEC}s (ideal: 6-12s) for clean LoRA & F5-TTS alignment.`,
      );
      return;
    }
    if (snippetDraftTooShort && activeSnippetDraftDuration !== null) {
      onError(`Clip is too short (${formatSec(activeSnippetDraftDuration)}). Record at least 6-12s.`);
      return;
    }
    setUploadingSnippet(true);
    setNotice(null);
    try {
      const form = new FormData();
      form.append("label", snippetLabel.trim() || `Snippet ${voice.snippets.length + 1}`);
      form.append("text", cleanText);
      form.append("audio", payloadFile);
      const res = await api.addVoiceSnippet(voice.id, form);
      setSnippetLabel("");
      setSnippetFile(null);
      setSnippetFileDuration(null);
      setRecordedBlob(null);
      setRecordedDuration(null);
      if (recordedUrl) {
        URL.revokeObjectURL(recordedUrl);
        setRecordedUrl(null);
      }
      setSelectedSnippetIds((prev) => [...prev, res.snippet.id]);
      setNotice(`Added "${res.snippet.label}" (${formatSec(res.snippet.duration_sec)}, converted to 24 kHz WAV).`);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to add snippet.");
    } finally {
      setUploadingSnippet(false);
    }
  };

  const handleDeleteSnippet = async (snippetId: string) => {
    try {
      await api.deleteVoiceSnippet(voice.id, snippetId);
      setSelectedSnippetIds((prev) => prev.filter((id) => id !== snippetId));
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to delete snippet.");
    }
  };

  const toggleSnippetSelection = (snippetId: string) => {
    setSelectedSnippetIds((prev) =>
      prev.includes(snippetId) ? prev.filter((id) => id !== snippetId) : [...prev, snippetId],
    );
  };

  const handleMergeSnippets = async () => {
    if (selectedSnippetIds.length === 0) {
      onError("Select at least one snippet to merge into the reference clip.");
      return;
    }
    setMerging(true);
    setNotice(null);
    try {
      const res = await api.mergeVoiceSnippets(voice.id, {
        snippet_ids: selectedSnippetIds,
        include_primary: mergeIncludePrimary,
        pause_seconds: mergePauseSec,
      });
      setAudioBust(String(Date.now()));
      setNotice(
        `Merged into primary reference clip (${formatSec(res.voice.duration_sec)}). Original clip backed up.`,
      );
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to merge snippets.");
    } finally {
      setMerging(false);
    }
  };

  const applyLoraPreset = (preset: "quick" | "balanced" | "deep") => {
    setLoraPreset(preset);
    if (preset === "quick") {
      setLoraRank(4);
      setLoraSteps(40);
      setLoraLr(0.0002);
    } else if (preset === "balanced") {
      setLoraRank(8);
      setLoraSteps(80);
      setLoraLr(0.00015);
    } else {
      setLoraRank(16);
      setLoraSteps(140);
      setLoraLr(0.0001);
    }
  };

  const handleTrainLora = async () => {
    setNotice(null);
    try {
      const { job } = await api.trainVoiceLora(voice.id, {
        rank: loraRank,
        alpha: loraRank * 2,
        steps: loraSteps,
        learning_rate: loraLr,
        include_primary: loraIncludePrimary,
        snippet_ids: voice.snippets.length > 0 ? voice.snippets.map((s) => s.id) : null,
      });
      onJobCreated(job);
      setNotice("LoRA training job queued. Watch live step & loss progress above.");
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to start LoRA training.");
    }
  };

  const handleToggleLoraEnabled = async () => {
    if (!voice.lora_adapter) return;
    setSavingLoraConfig(true);
    try {
      await api.updateVoiceLora(voice.id, { enabled: !voice.lora_adapter.enabled });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to toggle LoRA adapter.");
    } finally {
      setSavingLoraConfig(false);
    }
  };

  const handleApplyLoraScale = async (scale: number) => {
    setLoraScaleDraft(scale);
    if (!voice.lora_adapter) return;
    setSavingLoraConfig(true);
    try {
      await api.updateVoiceLora(voice.id, { scale });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update LoRA strength.");
    } finally {
      setSavingLoraConfig(false);
    }
  };

  const handleDeleteLora = async () => {
    if (!window.confirm(`Remove trained LoRA adapter for "${voice.name}"?`)) return;
    setSavingLoraConfig(true);
    try {
      await api.deleteVoiceLora(voice.id);
      setNotice("LoRA adapter removed. Voice now uses base F5-TTS zero-shot cloning.");
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to delete LoRA adapter.");
    } finally {
      setSavingLoraConfig(false);
    }
  };

  const previewAudioUrl =
    abMode === "original" && voice.original_audio_filename
      ? api.voiceOriginalAudioUrl(voice.id, audioBust)
      : api.voiceAudioUrl(voice.id, audioBust);

  return (
    <div
      className="drawer-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <section
        className="drawer-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="enhancer-drawer-title"
      >
        <header className="drawer-header">
          <div className="row-between">
            <div>
              <div className="row">
                <h2 id="enhancer-drawer-title" style={{ margin: 0, fontSize: "19px" }}>
                  Enhance Voice: {voice.name}
                </h2>
                {voice.enhanced && <span className="tag tag-success">DSP Cleaned</span>}
                {voice.lora_adapter?.enabled && <span className="tag tag-primary">LoRA Active</span>}
              </div>
              <p style={{ margin: "4px 0 0", fontSize: "13px", color: "var(--text-secondary)" }}>
                Crop to the 6-11s sweet spot, clean background noise, bank extra iOS .m4a snippets, or train a custom
                local LoRA voice adapter.
              </p>
            </div>
            <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close Voice Enhancer">
              Close
            </button>
          </div>

          <div className="segmented" role="tablist" aria-label="Voice Enhancer tools">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "dsp"}
              className={tab === "dsp" ? "active" : ""}
              onClick={() => setTab("dsp")}
            >
              1. Clean &amp; Crop
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "snippets"}
              className={tab === "snippets" ? "active" : ""}
              onClick={() => setTab("snippets")}
            >
              2. Snippet Bank ({voice.snippets.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "lora"}
              className={tab === "lora" ? "active" : ""}
              onClick={() => setTab("lora")}
            >
              3. LoRA Training {voice.lora_adapter ? "●" : ""}
            </button>
          </div>
        </header>

        <div className="drawer-body">
          {notice && (
            <div className="banner banner-info" role="status">
              <span>{notice}</span>
              <button type="button" className="btn btn-sm" onClick={() => setNotice(null)}>
                Dismiss
              </button>
            </div>
          )}

          {activeLoraJob && (
            <div className="banner banner-info" role="status" aria-live="polite">
              <div>
                <strong>Training Voice LoRA:</strong> {activeLoraJob.message}
              </div>
              <span className="mono">{activeLoraJob.elapsed_sec.toFixed(1)}s</span>
            </div>
          )}

          {/* TAB 1: CLEAN & CROP */}
          {tab === "dsp" && (
            <>
              <div className="card stack">
                <div className="row-between">
                  <div>
                    <strong style={{ fontSize: "14px" }}>Reference Waveform &amp; Crop Selection</strong>
                    <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "2px" }}>
                      Drag across the waveform to pick your cleanest 6-11 second segment, or leave empty to process the
                      full clip.
                    </div>
                  </div>
                  <span className={`tag ${durationQuality.tone}`}>{durationQuality.label}</span>
                </div>

                {voice.original_audio_filename && (
                  <div className="row-between card-subtle">
                    <div className="row">
                      <strong style={{ fontSize: "12px" }}>A/B Preview:</strong>
                      <div className="segmented" role="group" aria-label="A/B audio comparison">
                        <button
                          type="button"
                          className={abMode === "enhanced" ? "active" : ""}
                          onClick={() => setAbMode("enhanced")}
                        >
                          Enhanced (Active)
                        </button>
                        <button
                          type="button"
                          className={abMode === "original" ? "active" : ""}
                          onClick={() => setAbMode("original")}
                        >
                          Original Backup
                        </button>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={applyingDsp}
                      onClick={() => void handleRevertAudio()}
                    >
                      Revert to Original
                    </button>
                  </div>
                )}

                <WaveformEditor
                  audioUrl={previewAudioUrl}
                  peaks={waveform?.peaks ?? []}
                  durationSec={voice.duration_sec}
                  height={98}
                  selectable={abMode === "enhanced"}
                  regions={cropRegion ? [cropRegion] : []}
                  activeRegionIndex={0}
                  onCreateRegion={(s, e) => setCropRegion({ start_sec: s, end_sec: e })}
                />

                <div className="row-between">
                  {cropRegion ? (
                    <div className="row">
                      <span className="tag tag-primary mono">
                        Crop: {formatSec(cropRegion.start_sec)} - {formatSec(cropRegion.end_sec)} (
                        {formatSec(cropRegion.end_sec - cropRegion.start_sec)})
                      </span>
                      <button type="button" className="btn btn-sm" onClick={() => setCropRegion(null)}>
                        Clear Crop
                      </button>
                    </div>
                  ) : (
                    <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                      No crop selected - DSP cleanup will process the entire {formatSec(voice.duration_sec)} clip.
                    </span>
                  )}
                </div>
              </div>

              <div className="card stack">
                <strong style={{ fontSize: "14px" }}>1-Click Studio DSP Cleanup</strong>

                <div className="grid-2">
                  <div className="field">
                    <label htmlFor="dsp-highpass">High-Pass Rumble Filter</label>
                    <select
                      id="dsp-highpass"
                      className="select"
                      value={highpassHz}
                      onChange={(e) => setHighpassHz(Number(e.target.value))}
                    >
                      <option value={0}>Off (0 Hz)</option>
                      <option value={80}>80 Hz - Studio Vocal (Recommended)</option>
                      <option value={100}>100 Hz - Heavy Room Rumble / AC</option>
                      <option value={120}>120 Hz - Aggressive Mic Proximity</option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="dsp-denoise">
                      Spectral Denoise Strength:{" "}
                      <span className="mono">{Math.round(denoiseStrength * 100)}%</span>
                    </label>
                    <div className="range-row">
                      <input
                        id="dsp-denoise"
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={denoiseStrength}
                        onChange={(e) => setDenoiseStrength(Number(e.target.value))}
                      />
                    </div>
                  </div>
                </div>

                <div className="grid-2">
                  <div className="field">
                    <label htmlFor="dsp-rms">
                      Target Loudness (RMS): <span className="mono">{targetRms.toFixed(2)}</span>
                    </label>
                    <div className="range-row">
                      <input
                        id="dsp-rms"
                        type="range"
                        min={0.05}
                        max={0.14}
                        step={0.01}
                        value={targetRms}
                        onChange={(e) => setTargetRms(Number(e.target.value))}
                      />
                    </div>
                  </div>

                  <div className="stack" style={{ justifyContent: "center", gap: "8px" }}>
                    <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={trimSilence}
                        onChange={(e) => setTrimSilence(e.target.checked)}
                      />
                      Trim leading &amp; trailing silence
                    </label>

                    {voice.original_audio_filename && !cropRegion && (
                      <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                        <input
                          type="checkbox"
                          checked={fromOriginal}
                          onChange={(e) => setFromOriginal(e.target.checked)}
                        />
                        Re-process cleanly from Original Backup
                      </label>
                    )}
                  </div>
                </div>

                <div className="field">
                  <label htmlFor="dsp-ref-text">
                    Reference Transcript (update if you cropped out words at the start or end)
                  </label>
                  <textarea
                    id="dsp-ref-text"
                    className="textarea"
                    style={{ minHeight: "76px" }}
                    value={refTextDraft}
                    onChange={(e) => setRefTextDraft(e.target.value)}
                  />
                </div>

                <div className="row-between">
                  <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                    Original audio is automatically backed up before the first edit.
                  </span>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={applyingDsp}
                    onClick={() => void handleApplyDsp()}
                  >
                    {applyingDsp
                      ? "Processing DSP..."
                      : cropRegion
                        ? "Apply Crop & Clean Audio"
                        : "Run 1-Click Studio Cleanup"}
                  </button>
                </div>
              </div>
            </>
          )}

          {/* TAB 2: MULTI-SNIPPET BANK */}
          {tab === "snippets" && (
            <>
              <div className="card stack">
                <div className="row-between">
                  <div>
                    <strong style={{ fontSize: "14px" }}>Saved Voice Snippets ({voice.snippets.length})</strong>
                    <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "2px" }}>
                      Collect 3-10s clips across varied moods. Merge selected clips into one richer reference WAV or use
                      the full bank for LoRA training.
                    </div>
                  </div>
                  <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                    Bank total: {formatSec(voice.snippets.reduce((sum, s) => sum + s.duration_sec, 0))}
                  </span>
                </div>

                {voice.snippets.length === 0 ? (
                  <div className="card-subtle" style={{ fontSize: "13px", color: "var(--text-secondary)" }}>
                    No extra snippets yet. Record a short line or drop an iPhone Voice Memo (.m4a) below to start
                    building this voice bank.
                  </div>
                ) : (
                  <div className="stack">
                    {voice.snippets.map((s) => {
                      const checked = selectedSnippetIds.includes(s.id);
                      return (
                        <div key={s.id} className={`snippet-row${checked ? " selected" : ""}`}>
                          <div className="row-between">
                            <label className="row" style={{ cursor: "pointer", fontWeight: 600, fontSize: "13px" }}>
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => toggleSnippetSelection(s.id)}
                              />
                              <span>{s.label}</span>
                              <span className="tag">{s.source_format}</span>
                              <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                                {formatSec(s.duration_sec)}
                              </span>
                            </label>
                            <button
                              type="button"
                              className="btn btn-sm btn-danger"
                              onClick={() => void handleDeleteSnippet(s.id)}
                            >
                              Remove
                            </button>
                          </div>

                          <div style={{ fontSize: "13px", color: "var(--text-primary)", lineHeight: 1.45 }}>
                            “{s.text}”
                          </div>

                          <audio
                            controls
                            preload="none"
                            src={api.voiceSnippetAudioUrl(voice.id, s.id)}
                            style={{ width: "100%", height: "32px" }}
                          />
                        </div>
                      );
                    })}

                    <div className="card-subtle stack">
                      <div className="row-between">
                        <strong style={{ fontSize: "13px" }}>Merge Selected into Primary Reference Clip</strong>
                        <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                          {selectedSnippetIds.length} selected
                        </span>
                      </div>

                      <div className="grid-2">
                        <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            checked={mergeIncludePrimary}
                            onChange={(e) => setMergeIncludePrimary(e.target.checked)}
                          />
                          Also prepend current primary reference ({formatSec(voice.duration_sec)})
                        </label>

                        <div className="field">
                          <label htmlFor="merge-pause">
                            Breath pause between clips: <span className="mono">{mergePauseSec.toFixed(2)}s</span>
                          </label>
                          <div className="range-row">
                            <input
                              id="merge-pause"
                              type="range"
                              min={0.1}
                              max={0.6}
                              step={0.05}
                              value={mergePauseSec}
                              onChange={(e) => setMergePauseSec(Number(e.target.value))}
                            />
                          </div>
                        </div>
                      </div>

                      <div className="row-between">
                        <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                          Target merged length: 6-12s works best for zero-shot F5-TTS cloning.
                        </span>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={merging || selectedSnippetIds.length === 0}
                          onClick={() => void handleMergeSnippets()}
                        >
                          {merging ? "Merging..." : "Merge Selected into Reference"}
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <form className="card stack" onSubmit={(e) => void handleAddSnippet(e)}>
                <div className="row-between">
                  <strong style={{ fontSize: "14px" }}>Add New Audio Snippet</strong>
                  <div className="segmented" role="tablist" aria-label="Snippet capture mode">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={snippetMode === "upload"}
                      className={snippetMode === "upload" ? "active" : ""}
                      onClick={() => setSnippetMode("upload")}
                    >
                      Drop iOS .m4a / Audio
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={snippetMode === "record"}
                      className={snippetMode === "record" ? "active" : ""}
                      onClick={() => setSnippetMode("record")}
                    >
                      Record with Mic
                    </button>
                  </div>
                </div>

                <div className="field">
                  <label htmlFor="snippet-label">Snippet Label (e.g. Calm, Emphatic, Whisper)</label>
                  <input
                    id="snippet-label"
                    className="input"
                    placeholder={`Snippet ${voice.snippets.length + 1}`}
                    value={snippetLabel}
                    onChange={(e) => setSnippetLabel(e.target.value)}
                  />
                </div>

                {snippetMode === "upload" ? (
                  <div
                    className={`dropzone${snippetDragOver ? " drag-over" : ""}`}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setSnippetDragOver(true);
                    }}
                    onDragLeave={() => setSnippetDragOver(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setSnippetDragOver(false);
                      const f = e.dataTransfer.files?.[0];
                      if (f) setSnippetFile(f);
                    }}
                    onClick={() => snippetInputRef.current?.click()}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        snippetInputRef.current?.click();
                      }
                    }}
                  >
                    <input
                      ref={snippetInputRef}
                      type="file"
                      accept=".m4a,.caf,.aac,.wav,.mp3,.flac,.ogg,.aif,.aiff,.webm,audio/*"
                      style={{ display: "none" }}
                      onChange={(e) => setSnippetFile(e.target.files?.[0] ?? null)}
                    />
                    <div className="dropzone-title">
                      {snippetFile
                        ? `Selected: ${snippetFile.name}${
                            snippetFileDuration !== null ? ` (${formatSec(snippetFileDuration)})` : ""
                          }`
                        : "Drop an iPhone Voice Memo (.m4a) or audio clip here (6-12s ideal, max 12.5s)"}
                    </div>
                    <div className="dropzone-hint">
                      Auto-converts .m4a, .caf, .aac, .mp3, .flac, .wav to 24 kHz mono WAV via macOS afconvert
                    </div>
                  </div>
                ) : (
                  <div className="card-subtle stack">
                    <div className="row-between">
                      <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                        Pick a calibration line (aim for 6-12s, max 12.5s):
                      </span>
                      <div className="row">
                        {prompts.map((p) => (
                          <button
                            key={p.id}
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              setSnippetLabel(p.title);
                              setSnippetText(p.text);
                            }}
                          >
                            {p.title}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="row">
                      {!recording ? (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => void startSnippetRecording()}
                        >
                          Start Recording
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => void stopSnippetRecording()}
                        >
                          Stop ({formatSec(recElapsed)})
                        </button>
                      )}
                      <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                        {recording
                          ? recElapsed > MAX_LORA_CLIP_SEC
                            ? "Over 12.5s limit - stop & keep clips 6-12s"
                            : "Recording..."
                          : recordedBlob && recordedDuration !== null
                            ? `Clip ready (${formatSec(recordedDuration)})`
                            : "Idle"}
                      </span>
                    </div>

                    <div className="meter-track">
                      <div className="meter-fill" style={{ width: `${Math.round(recLevel * 100)}%` }} />
                    </div>

                    {recordedUrl && <audio controls src={recordedUrl} style={{ width: "100%", height: "32px" }} />}
                  </div>
                )}

                {snippetDraftTooLong && activeSnippetDraftDuration !== null && (
                  <div className="banner banner-error" role="alert">
                    <span>
                      <strong>Clip too long ({formatSec(activeSnippetDraftDuration)}):</strong> Snippets must be{" "}
                      <strong>&le; 12.5s</strong> (ideal: 6-12s) so LoRA training aligns accurately without slowing down
                      or drifting. Trim or split longer recordings into 6-12s clips first.
                    </span>
                  </div>
                )}

                <div className="field">
                  <label htmlFor="snippet-text">Exact Spoken Transcript</label>
                  <textarea
                    id="snippet-text"
                    className="textarea"
                    style={{ minHeight: "72px" }}
                    value={snippetText}
                    onChange={(e) => setSnippetText(e.target.value)}
                    required
                  />
                </div>

                <div className="row-between">
                  <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                    Ideal snippet length: 6-12s (max 12.5s). Stays local in studio_data/.
                  </span>
                  <button
                    type="submit"
                    className="btn btn-primary btn-sm"
                    disabled={uploadingSnippet || snippetDraftTooLong || snippetDraftTooShort}
                  >
                    {uploadingSnippet ? "Converting & Saving..." : "+ Add Snippet to Bank"}
                  </button>
                </div>
              </form>
            </>
          )}

          {/* TAB 3: LORA VOICE TRAINING */}
          {tab === "lora" && (
            <>
              {voice.lora_adapter && (
                <div className="card stack">
                  <div className="row-between">
                    <div className="row">
                      <strong style={{ fontSize: "15px" }}>Trained Voice LoRA Adapter</strong>
                      <span className={`tag ${voice.lora_adapter.enabled ? "tag-success" : "tag-warning"}`}>
                        {voice.lora_adapter.enabled ? "Active on Synthesis" : "Bypassed"}
                      </span>
                    </div>
                    <div className="row">
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={savingLoraConfig}
                        onClick={() => void handleToggleLoraEnabled()}
                      >
                        {voice.lora_adapter.enabled ? "Bypass LoRA" : "Enable LoRA"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        disabled={savingLoraConfig}
                        onClick={() => void handleDeleteLora()}
                      >
                        Delete
                      </button>
                    </div>
                  </div>

                  <div className="metric-grid">
                    <div className="metric-box">
                      <span className="metric-label">Rank / Alpha</span>
                      <span className="metric-value mono">
                        r={voice.lora_adapter.rank} / α={voice.lora_adapter.alpha}
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Steps / Clips</span>
                      <span className="metric-value mono">
                        {voice.lora_adapter.steps} / {voice.lora_adapter.snippet_count}
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Final Loss</span>
                      <span className="metric-value mono">{voice.lora_adapter.final_loss.toFixed(4)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Adapter Size</span>
                      <span className="metric-value mono">{voice.lora_adapter.size_kb} KB</span>
                    </div>
                  </div>

                  <div className="field">
                    <label htmlFor="lora-scale-slider">
                      LoRA Strength (Influence on Timbre &amp; Cadence):{" "}
                      <span className="mono">{loraScaleDraft.toFixed(2)}x</span>
                    </label>
                    <div className="range-row">
                      <input
                        id="lora-scale-slider"
                        type="range"
                        min={0}
                        max={1.5}
                        step={0.05}
                        value={loraScaleDraft}
                        disabled={!voice.lora_adapter.enabled || savingLoraConfig}
                        onChange={(e) => setLoraScaleDraft(Number(e.target.value))}
                        onMouseUp={() => void handleApplyLoraScale(loraScaleDraft)}
                        onTouchEnd={() => void handleApplyLoraScale(loraScaleDraft)}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!voice.lora_adapter.enabled || savingLoraConfig}
                        onClick={() => void handleApplyLoraScale(loraScaleDraft)}
                      >
                        Apply
                      </button>
                    </div>
                    <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                      Tip: 0.70x - 1.00x keeps natural prosody while locking in your voice identity. Every Quick
                      Generate, Script Studio chunk, and Word Fine-Tune automatically uses this LoRA when active.
                    </span>
                  </div>
                </div>
              )}

              <div className="card stack">
                <div className="row-between">
                  <div>
                    <strong style={{ fontSize: "14px" }}>
                      {voice.lora_adapter ? "Retrain Local F5-TTS LoRA Adapter" : "Train Local F5-TTS LoRA Adapter"}
                    </strong>
                    <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "2px" }}>
                      Fine-tunes lightweight attention LoRA adapters (to_q, to_k, to_v, to_out) directly on your Apple
                      Silicon GPU / CPU without modifying base weights.
                    </div>
                  </div>
                  <span className={`tag ${totalTrainingSec >= 15 ? "tag-success" : "tag-warning"}`}>
                    {totalTrainingClips} clip{totalTrainingClips === 1 ? "" : "s"} · {formatSec(totalTrainingSec)}
                  </span>
                </div>

                {totalTrainingSec < 15 && (
                  <div className="card-subtle" style={{ fontSize: "13px", color: "var(--text-secondary)" }}>
                    <strong>Tip for best results:</strong> Add 2-5 varied snippets (15-60s total) in the{" "}
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ marginLeft: "4px", marginRight: "4px" }}
                      onClick={() => setTab("snippets")}
                    >
                      Snippet Bank
                    </button>{" "}
                    before training so the adapter captures your full vocal range without overfitting.
                  </div>
                )}

                <div className="field">
                  <label>Training Profile</label>
                  <div className="segmented" role="group" aria-label="LoRA training preset">
                    <button
                      type="button"
                      className={loraPreset === "quick" ? "active" : ""}
                      onClick={() => applyLoraPreset("quick")}
                    >
                      Quick (r=4, 40 steps)
                    </button>
                    <button
                      type="button"
                      className={loraPreset === "balanced" ? "active" : ""}
                      onClick={() => applyLoraPreset("balanced")}
                    >
                      Balanced (r=8, 80 steps)
                    </button>
                    <button
                      type="button"
                      className={loraPreset === "deep" ? "active" : ""}
                      onClick={() => applyLoraPreset("deep")}
                    >
                      Deep (r=16, 140 steps)
                    </button>
                  </div>
                </div>

                <div className="grid-2">
                  <div className="field">
                    <label htmlFor="lora-rank">Adapter Rank</label>
                    <select
                      id="lora-rank"
                      className="select"
                      value={loraRank}
                      onChange={(e) => setLoraRank(Number(e.target.value))}
                    >
                      <option value={4}>Rank 4 (Ultra-light, ~0.8 MB)</option>
                      <option value={8}>Rank 8 (Balanced, ~1.6 MB)</option>
                      <option value={16}>Rank 16 (High capacity, ~3.2 MB)</option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="lora-steps">
                      Training Steps: <span className="mono">{loraSteps}</span>
                    </label>
                    <div className="range-row">
                      <input
                        id="lora-steps"
                        type="range"
                        min={20}
                        max={200}
                        step={10}
                        value={loraSteps}
                        onChange={(e) => setLoraSteps(Number(e.target.value))}
                      />
                    </div>
                  </div>
                </div>

                {oversizedTrainingClips.length > 0 && (
                  <div className="banner banner-error" role="alert">
                    <div>
                      <strong>Clip length check failed (max 12.5s, ideal 6-12s):</strong>{" "}
                      {oversizedTrainingClips.map((c) => `${c.label} (${formatSec(c.duration)})`).join(", ")}. Overly
                      long clips hurt LoRA alignment and slow down training.
                    </div>
                    {oversizedTrainingClips.some((c) => c.isPrimary) && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => setTab("dsp")}
                      >
                        Crop Primary -&gt;
                      </button>
                    )}
                  </div>
                )}

                <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={loraIncludePrimary}
                    onChange={(e) => setLoraIncludePrimary(e.target.checked)}
                  />
                  Include primary reference clip ({formatSec(voice.duration_sec)}
                  {voice.duration_sec > MAX_LORA_CLIP_SEC ? " - over 12.5s limit, crop or uncheck" : ""}) alongside all{" "}
                  {voice.snippets.length} snippets
                </label>

                <div className="row-between">
                  <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                    Runs locally on your GPU/CPU. Every clip must be 1-12.5s (6-12s ideal).
                  </span>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isBusy || totalTrainingClips === 0 || oversizedTrainingClips.length > 0}
                    onClick={() => void handleTrainLora()}
                  >
                    {activeLoraJob
                      ? "Training LoRA..."
                      : voice.lora_adapter
                        ? "Retrain LoRA Adapter"
                        : "Train Voice LoRA"}
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
