import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type {
  HardwareProfile,
  RecordingPrompt,
  StudioJob,
  SystemLimits,
  TranscriptionResult,
  VoiceProfile,
} from "../types";
import { WavRecorder } from "../wavRecorder";
import { VoiceEnhancerDrawer } from "./VoiceEnhancerDrawer";
import { formatSec } from "./WaveformEditor";

interface VoiceLibraryViewProps {
  voices: VoiceProfile[];
  prompts: RecordingPrompt[];
  limits: SystemLimits;
  hardware: HardwareProfile | null;
  speechAvailable: boolean;
  activeJobs: StudioJob[];
  isBusy: boolean;
  onRefresh: () => Promise<void>;
  onJobCreated: (job: StudioJob) => void;
  onUseVoiceInQuick: (voiceId: string) => void;
  onOpenWordEnhance: (voiceId: string) => void;
  onError: (msg: string) => void;
}

export function VoiceLibraryView({
  voices,
  prompts,
  limits,
  hardware,
  speechAvailable,
  activeJobs,
  isBusy,
  onRefresh,
  onJobCreated,
  onUseVoiceInQuick,
  onOpenWordEnhance,
  onError,
}: VoiceLibraryViewProps) {
  const [showCreate, setShowCreate] = useState(voices.length === 0);
  const [mode, setMode] = useState<"upload" | "record">("upload");

  // Step 1: Upload or Record
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordSec, setRecordSec] = useState(0);
  const [recordLevel, setRecordLevel] = useState(0);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const [selectedPromptId, setSelectedPromptId] = useState<string>("");

  // Step 2: Configure (with sensible hardware defaults)
  const [name, setName] = useState("");
  const [refText, setRefText] = useState("");
  const [tags, setTags] = useState("");
  const [setAsDefault, setSetAsDefault] = useState(false);
  const [autoCrop, setAutoCrop] = useState(true);
  const [loraRank, setLoraRank] = useState(limits.recommended_lora_rank);
  const [loraSteps, setLoraSteps] = useState(limits.recommended_lora_steps);
  const [stepsDraft, setStepsDraft] = useState(String(limits.recommended_lora_steps));
  const loraLr = 0.0001;

  // Live Apple Speech preview
  const [transcribing, setTranscribing] = useState(false);
  const [previewStt, setPreviewStt] = useState<TranscriptionResult | null>(null);

  // Step 3: Submit
  const [submittingAction, setSubmittingAction] = useState<"train" | "save" | null>(null);

  // Collection card actions
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editRefText, setEditRefText] = useState("");
  const [editTags, setEditTags] = useState("");
  const [prepVoiceId, setPrepVoiceId] = useState<string | null>(null);
  const [autoPreparingId, setAutoPreparingId] = useState<string | null>(null);
  const [quickTrainingId, setQuickTrainingId] = useState<string | null>(null);

  const recorderRef = useRef<WavRecorder | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    setLoraRank(limits.recommended_lora_rank);
    setLoraSteps(limits.recommended_lora_steps);
    setStepsDraft(String(limits.recommended_lora_steps));
  }, [limits.recommended_lora_rank, limits.recommended_lora_steps]);

  const activePrompt = selectedPromptId ? prompts.find((p) => p.id === selectedPromptId) ?? null : null;
  const prepVoice = prepVoiceId ? voices.find((v) => v.id === prepVoiceId) ?? null : null;

  const runPreviewTranscription = async (blob: File | Blob, filename: string, nextAutoCrop = autoCrop) => {
    if (!speechAvailable) return;
    setTranscribing(true);
    try {
      const { transcription } = await api.transcribeAudioFile(blob, filename);
      setPreviewStt(transcription);
      const primarySplit = transcription.recommended_splits?.find((s) => s.is_primary);
      const cropText =
        nextAutoCrop && transcription.duration_sec > limits.max_snippet_sec
          ? primarySplit?.text || transcription.recommended_crop?.text || transcription.text
          : transcription.text;
      if (cropText) {
        setRefText(cropText);
      }
    } catch {
      // Non-fatal: server will fall back or user can edit manually
    } finally {
      setTranscribing(false);
    }
  };

  const handleSelectFile = (file: File | null) => {
    setSelectedFile(file);
    setPreviewStt(null);
    if (!file) return;
    if (!name.trim()) {
      const stem = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim();
      if (stem) setName(stem);
    }
    void runPreviewTranscription(file, file.name);
  };

  const startRecording = async () => {
    try {
      const rec = new WavRecorder();
      recorderRef.current = rec;
      if (recordedUrl) URL.revokeObjectURL(recordedUrl);
      setRecordedBlob(null);
      setRecordedUrl(null);
      setPreviewStt(null);
      setRecordSec(0);
      setRecordLevel(0);
      await rec.start((level, elapsedSec) => {
        setRecordLevel(level);
        setRecordSec(elapsedSec);
      });
      setRecording(true);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Could not access microphone.");
    }
  };

  const stopRecording = async () => {
    if (!recorderRef.current) return;
    try {
      const { blob, durationSec } = await recorderRef.current.stop();
      setRecording(false);
      setRecordLevel(0);
      setRecordSec(durationSec);
      setRecordedBlob(blob);
      setRecordedUrl(URL.createObjectURL(blob));
      if (activePrompt?.text) {
        setRefText(activePrompt.text);
      } else {
        void runPreviewTranscription(blob, "mic_recording.wav");
      }
    } catch (err) {
      setRecording(false);
      onError(err instanceof Error ? err.message : "Failed to finalize recording.");
    }
  };

  const resetCreateForm = () => {
    setName("");
    setRefText("");
    setTags("");
    setSetAsDefault(false);
    setSelectedFile(null);
    setPreviewStt(null);
    if (recordedUrl) URL.revokeObjectURL(recordedUrl);
    setRecordedBlob(null);
    setRecordedUrl(null);
    setShowCreate(false);
  };

  const handleSubmitVoice = async (andTrain: boolean) => {
    if (!name.trim()) {
      onError("Enter a name for this voice.");
      return;
    }
    const audioPayload = mode === "record" ? recordedBlob : selectedFile;
    if (!audioPayload) {
      onError(mode === "record" ? "Record a voice sample first." : "Select or drop an audio sample first.");
      return;
    }

    setSubmittingAction(andTrain ? "train" : "save");
    try {
      const form = new FormData();
      form.append("name", name.trim());
      form.append("ref_text", refText.trim());
      form.append("tags", tags.trim());
      form.append("is_default", String(setAsDefault));
      form.append("auto_crop", String(autoCrop));
      if (mode === "record") {
        form.append("audio", audioPayload, `${name.trim().replace(/\s+/g, "_")}.wav`);
      } else {
        form.append("audio", audioPayload);
      }

      const { voice } = await api.createVoice(form);
      await onRefresh();

      if (andTrain) {
        const safeSteps = Math.max(10, Math.min(loraSteps || limits.recommended_lora_steps, limits.max_lora_steps));
        const { job } = await api.trainVoiceLora(voice.id, {
          rank: loraRank,
          alpha: loraRank * 2,
          steps: safeSteps,
          learning_rate: loraLr,
          include_primary: true,
          use_rl: true,
          auto_split_long: true,
        });
        onJobCreated(job);
      }

      resetCreateForm();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to create voice.");
    } finally {
      setSubmittingAction(null);
    }
  };

  const handleAutoPrepare = async (voice: VoiceProfile) => {
    setAutoPreparingId(voice.id);
    try {
      await api.autoPrepareVoice(voice.id, { apply_dsp: true });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Auto-prepare failed.");
    } finally {
      setAutoPreparingId(null);
    }
  };

  const handleQuickQueueTrain = async (voice: VoiceProfile) => {
    setQuickTrainingId(voice.id);
    try {
      const { job } = await api.trainVoiceLora(voice.id, {
        rank: limits.recommended_lora_rank,
        alpha: limits.recommended_lora_rank * 2,
        steps: limits.recommended_lora_steps,
        learning_rate: 0.00015,
        include_primary: true,
        use_rl: true,
        auto_split_long: true,
      });
      onJobCreated(job);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to queue RL-LoRA training.");
    } finally {
      setQuickTrainingId(null);
    }
  };

  const handleSetDefault = async (voiceId: string) => {
    try {
      await api.updateVoice(voiceId, { is_default: true });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to set default voice.");
    }
  };

  const handleDeleteVoice = async (voice: VoiceProfile) => {
    if (!window.confirm(`Delete voice "${voice.name}"?`)) return;
    try {
      await api.deleteVoice(voice.id);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to delete voice.");
    }
  };

  const startEditing = (voice: VoiceProfile) => {
    setEditingId(voice.id);
    setEditName(voice.name);
    setEditRefText(voice.ref_text);
    setEditTags(voice.tags.join(", "));
  };

  const saveEditing = async (voiceId: string) => {
    try {
      await api.updateVoice(voiceId, {
        name: editName.trim(),
        ref_text: editRefText.trim(),
        tags: editTags
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
      });
      setEditingId(null);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update voice.");
    }
  };

  const hasAudioReady = Boolean(mode === "record" ? recordedBlob : selectedFile);

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <span className="eyebrow">Collection</span>
          <h1 className="page-title">Voices</h1>
          <p className="page-subtitle">
            Upload or record a voice sample, verify its auto-detected transcript and hardware defaults, and queue LoRA
            training in one flow.
          </p>
        </div>

        <button
          type="button"
          className={showCreate ? "btn" : "btn btn-primary"}
          onClick={() => setShowCreate((s) => !s)}
        >
          {showCreate ? "Close New Voice" : "New Voice"}
        </button>
      </div>

      {showCreate && (
        <section className="card stack" aria-label="Create and train a new voice">
          <div className="row-between">
            <div className="step-flow">
              <span className={`step-pill${!hasAudioReady ? " active" : ""}`}>
                <span className="step-num">1</span> Upload or Record
              </span>
              <span>-&gt;</span>
              <span className={`step-pill${hasAudioReady ? " active" : ""}`}>
                <span className="step-num">2</span> Config & Defaults
              </span>
              <span>-&gt;</span>
              <span className="step-pill">
                <span className="step-num">3</span> Queue Train
              </span>
            </div>

            <div className="segmented" role="tablist" aria-label="Capture method">
              <button
                type="button"
                className={mode === "upload" ? "active" : ""}
                onClick={() => setMode("upload")}
              >
                Upload File
              </button>
              <button
                type="button"
                className={mode === "record" ? "active" : ""}
                onClick={() => setMode("record")}
              >
                Record Mic
              </button>
            </div>
          </div>

          {/* Step 1: Capture */}
          {mode === "upload" ? (
            <div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.m4a,.mp3,.aac,.flac,.caf,.aiff,audio/*"
                style={{ display: "none" }}
                onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
              />
              <div
                className={`dropzone${dragOver ? " drag-over" : ""}`}
                role="button"
                tabIndex={0}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  const file = e.dataTransfer.files?.[0] ?? null;
                  if (file) handleSelectFile(file);
                }}
              >
                <span className="dropzone-title">
                  {selectedFile ? selectedFile.name : "Drop Voice Memo (.m4a, .wav, .mp3) or click to browse"}
                </span>
                <span className="dropzone-hint">
                  Ideal clip: {limits.ideal_min_ref_sec}-{limits.ideal_max_ref_sec}s · Long recordings are
                  automatically cropped to the clearest sentence while preserving your original file.
                </span>
              </div>
            </div>
          ) : (
            <div className="card-subtle stack" style={{ gap: "12px" }}>
              {prompts.length > 0 && (
                <div className="field">
                  <label htmlFor="rec-prompt">Optional Reading Script</label>
                  <select
                    id="rec-prompt"
                    className="select"
                    value={selectedPromptId}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      setSelectedPromptId(nextId);
                      const p = prompts.find((item) => item.id === nextId);
                      if (p) setRefText(p.text);
                    }}
                  >
                    <option value="">Freestyle (auto-transcribed via Apple Speech)</option>
                    {prompts.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.title} · {p.mood}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {activePrompt && (
                <blockquote className="voice-quote" style={{ fontSize: "14px" }}>
                  "{activePrompt.text}"
                </blockquote>
              )}

              <div className="row-between">
                <div className="row">
                  {!recording ? (
                    <button type="button" className="btn btn-primary" onClick={() => void startRecording()}>
                      {recordedBlob ? "Record Again" : "Start Recording"}
                    </button>
                  ) : (
                    <button type="button" className="btn btn-danger" onClick={() => void stopRecording()}>
                      Stop ({formatSec(recordSec)})
                    </button>
                  )}
                  <span className="mono" style={{ fontSize: "12px", color: "var(--text-muted)" }}>
                    Target {limits.ideal_min_ref_sec}-{limits.ideal_max_ref_sec}s (max {limits.max_safe_ref_sec}s)
                  </span>
                </div>
              </div>

              {recording && (
                <div className="meter-track" aria-label="Microphone input level">
                  <div className="meter-fill" style={{ width: `${Math.round(recordLevel * 100)}%` }} />
                </div>
              )}

              {recordedUrl && !recording && (
                <audio controls src={recordedUrl} style={{ width: "100%", height: "34px" }} />
              )}
            </div>
          )}

          {previewStt && (
            <div className="row" style={{ gap: "8px" }}>
              <span className="tag tag-success mono">Detected {formatSec(previewStt.duration_sec)}</span>
              {autoCrop && previewStt.duration_sec > limits.ideal_max_ref_sec && previewStt.recommended_crop && (
                <span className="tag tag-primary mono">
                  Smart crop: {formatSec(previewStt.recommended_crop.start_sec)} -{" "}
                  {formatSec(previewStt.recommended_crop.end_sec)}
                </span>
              )}
            </div>
          )}

          {/* Step 2: Name, Auto-Transcript, & Collapsible Defaults */}
          <div className="grid-2">
            <div className="field">
              <label htmlFor="nv-name">Voice Name</label>
              <input
                id="nv-name"
                className="input"
                placeholder="e.g. 80s Synth Narrator"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="nv-tags">Style Tags (optional)</label>
              <input
                id="nv-tags"
                className="input"
                placeholder="e.g. 80s, warm, broadcast"
                value={tags}
                onChange={(e) => setTags(e.target.value)}
              />
            </div>
          </div>

          <div className="field">
            <div className="row-between">
              <label htmlFor="nv-ref-text">
                Spoken Transcript{" "}
                {transcribing
                  ? "(Detecting with Apple Speech...)"
                  : speechAvailable
                    ? "(Auto-filled by Apple Speech)"
                    : ""}
              </label>
              {speechAvailable && hasAudioReady && (
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  disabled={transcribing}
                  onClick={() => {
                    const payload = mode === "record" ? recordedBlob : selectedFile;
                    if (payload) {
                      void runPreviewTranscription(
                        payload,
                        selectedFile?.name ?? "recording.wav",
                      );
                    }
                  }}
                >
                  Re-detect Transcript
                </button>
              )}
            </div>
            <textarea
              id="nv-ref-text"
              className="textarea"
              placeholder={
                speechAvailable
                  ? "Drop or record audio above to auto-fill, or leave blank to auto-transcribe on save..."
                  : "Type the exact words spoken in the reference clip..."
              }
              value={refText}
              onChange={(e) => setRefText(e.target.value)}
            />
            {previewStt && (
              <span className="field-hint">
                {previewStt.duration_sec > limits.max_snippet_sec && previewStt.recommended_splits?.length
                  ? autoCrop
                    ? `Over ${limits.max_snippet_sec}s (${formatSec(previewStt.duration_sec)}) · Will auto-split into 1 primary clip + ${Math.max(0, previewStt.recommended_splits.length - 1)} training snippets.`
                    : `Over ${limits.max_snippet_sec}s (${formatSec(previewStt.duration_sec)}) · Auto-split disabled.`
                  : `Sub-limit (${formatSec(previewStt.duration_sec)} <= ${limits.max_snippet_sec}s) · Kept intact as-is.`}
              </span>
            )}
          </div>

          <details className="disclosure">
            <summary>
              <span>
                Configuration · RL-LoRA Defaults (Rank {loraRank} · {loraSteps} steps ·{" "}
                {autoCrop ? "Auto-split long clips" : "Keep single clip"})
              </span>
              <span className="mono" style={{ fontSize: "11.5px" }}>Adjust</span>
            </summary>
            <div className="disclosure-body">
              <div className="row" style={{ gap: "20px" }}>
                <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={autoCrop}
                    onChange={(e) => {
                      const next = e.target.checked;
                      setAutoCrop(next);
                      if (previewStt) {
                        const pri = previewStt.recommended_splits?.find((s) => s.is_primary);
                        const txt =
                          next && previewStt.duration_sec > limits.max_snippet_sec
                            ? pri?.text || previewStt.recommended_crop?.text || previewStt.text
                            : previewStt.text;
                        if (txt) setRefText(txt);
                      }
                    }}
                  />
                  Auto-split recordings over {limits.max_snippet_sec}s into multi-clip training snippets (sub-limit kept as-is)
                </label>

                <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={setAsDefault}
                    onChange={(e) => setSetAsDefault(e.target.checked)}
                  />
                  Set as default studio voice
                </label>
              </div>

              <div className="grid-2">
                <div className="field">
                  <label>LoRA Adapter Rank</label>
                  <div className="segmented">
                    {[4, 8, 16].map((r) => (
                      <button
                        key={r}
                        type="button"
                        className={loraRank === r ? "active" : ""}
                        onClick={() => setLoraRank(r)}
                      >
                        Rank {r}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field">
                  <label htmlFor="nv-steps">
                    Training Steps ({hardware ? `${hardware.chip} max ${limits.max_lora_steps}` : `max ${limits.max_lora_steps}`})
                  </label>
                  <div className="range-row">
                    <input
                      aria-label="Training steps slider"
                      type="range"
                      min={10}
                      max={limits.max_lora_steps}
                      step={5}
                      value={Math.min(limits.max_lora_steps, Math.max(10, loraSteps || 10))}
                      onChange={(e) => {
                        const next = Number(e.target.value);
                        setLoraSteps(next);
                        setStepsDraft(String(next));
                      }}
                    />
                    <input
                      id="nv-steps"
                      type="number"
                      min={10}
                      max={limits.max_lora_steps}
                      step={5}
                      className="input mono"
                      style={{ width: "86px", textAlign: "right", padding: "7px 10px" }}
                      value={stepsDraft}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setStepsDraft(raw);
                        if (raw.trim() === "") return;
                        const parsed = Math.round(Number(raw));
                        if (!Number.isNaN(parsed)) {
                          setLoraSteps(Math.min(limits.max_lora_steps, Math.max(10, parsed)));
                        }
                      }}
                      onBlur={() => {
                        const parsed = Math.round(Number(stepsDraft));
                        const clamped = Number.isNaN(parsed) || stepsDraft.trim() === ""
                          ? loraSteps || limits.recommended_lora_steps
                          : Math.min(limits.max_lora_steps, Math.max(10, parsed));
                        setLoraSteps(clamped);
                        setStepsDraft(String(clamped));
                      }}
                    />
                  </div>
                </div>
              </div>
            </div>
          </details>

          {/* Step 3: Save & Queue Training */}
          <div className="row-between">
            <button
              type="button"
              className="btn"
              disabled={submittingAction !== null || transcribing}
              onClick={() => void handleSubmitVoice(false)}
            >
              {submittingAction === "save" ? "Saving..." : "Save Without Training"}
            </button>

            <button
              type="button"
              className="btn btn-primary"
              disabled={submittingAction !== null || transcribing || isBusy}
              onClick={() => void handleSubmitVoice(true)}
            >
              {submittingAction === "train" ? "Saving & Queueing..." : "Save & Queue Training"}
            </button>
          </div>
        </section>
      )}

      {/* Voice Gallery */}
      <div className="stack" style={{ gap: "16px" }}>
        {voices.map((voice) => {
          const overHardwareCap = voice.duration_sec > limits.max_safe_ref_sec;
          const isEditing = editingId === voice.id;
          const voiceJob = activeJobs.find((j) => j.kind === "lora_train" && j.meta?.voice_id === voice.id);

          return (
            <article key={voice.id} className="voice-card">
              <div className="row-between">
                <div className="row">
                  <h2 className="voice-title">{voice.name}</h2>
                  {voice.is_default && <span className="tag tag-primary">Default</span>}
                  <span className={`tag mono ${overHardwareCap ? "tag-danger" : ""}`}>
                    {formatSec(voice.duration_sec)}
                  </span>
                  {voice.snippets.length > 0 && (
                    <span className="tag mono">
                      +{voice.snippets.length} clip{voice.snippets.length !== 1 ? "s" : ""}
                    </span>
                  )}
                  {voice.lora_adapter && (
                    <span className={`tag ${voice.lora_adapter.enabled ? "tag-success" : ""}`}>
                      {voice.lora_adapter.use_rl !== false ? "RL-LoRA" : "LoRA"} r={voice.lora_adapter.rank}
                      {voice.lora_adapter.enabled ? "" : " (Off)"}
                    </span>
                  )}
                  {voice.tags.map((t) => (
                    <span key={t} className="tag">
                      {t}
                    </span>
                  ))}
                </div>

                <div className="row">
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={overHardwareCap}
                    onClick={() => onUseVoiceInQuick(voice.id)}
                  >
                    Generate
                  </button>

                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={Boolean(voiceJob) || quickTrainingId === voice.id || isBusy}
                    onClick={() => void handleQuickQueueTrain(voice)}
                  >
                    {voiceJob
                      ? "Training..."
                      : quickTrainingId === voice.id
                        ? "Queueing..."
                        : voice.lora_adapter
                          ? "RL Retrain"
                          : "RL Train"}
                  </button>

                  <button
                    type="button"
                    className="btn btn-sm btn-accent-soft"
                    onClick={() => onOpenWordEnhance(voice.id)}
                    title="Fine-tune individual words or phrases on generated takes"
                  >
                    Enhance Words
                  </button>

                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => setPrepVoiceId(voice.id)}
                  >
                    Clips & Config
                  </button>
                </div>
              </div>

              {overHardwareCap && (
                <div className="banner banner-warning">
                  <span>
                    Reference clip is <strong className="mono">{formatSec(voice.duration_sec)}</strong>, exceeding your{" "}
                    {hardware ? `${hardware.chip} (${hardware.memory_gb} GB)` : "system"} safe limit of{" "}
                    <strong className="mono">{limits.max_safe_ref_sec}s</strong>. Auto-Prepare splits the recording into
                    multiple sentence clips and automatically adds them onto this voice for RL-LoRA training.
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={autoPreparingId === voice.id}
                    onClick={() => void handleAutoPrepare(voice)}
                  >
                    {autoPreparingId === voice.id ? "Splitting..." : "Auto-Split & Prepare"}
                  </button>
                </div>
              )}

              {isEditing ? (
                <div className="card-subtle stack" style={{ gap: "10px" }}>
                  <div className="grid-2">
                    <div className="field">
                      <label>Name</label>
                      <input className="input" value={editName} onChange={(e) => setEditName(e.target.value)} />
                    </div>
                    <div className="field">
                      <label>Tags (comma separated)</label>
                      <input className="input" value={editTags} onChange={(e) => setEditTags(e.target.value)} />
                    </div>
                  </div>
                  <div className="field">
                    <label>Spoken Transcript</label>
                    <textarea
                      className="textarea"
                      value={editRefText}
                      onChange={(e) => setEditRefText(e.target.value)}
                    />
                  </div>
                  <div className="row">
                    <button type="button" className="btn btn-sm btn-primary" onClick={() => void saveEditing(voice.id)}>
                      Save
                    </button>
                    <button type="button" className="btn btn-sm btn-ghost" onClick={() => setEditingId(null)}>
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <blockquote className="voice-quote">"{voice.ref_text}"</blockquote>
              )}

              <div className="row-between">
                <audio
                  controls
                  src={api.voiceAudioUrl(voice.id, voice.updated_at)}
                  style={{ height: "34px", flex: 1, maxWidth: "460px" }}
                />

                <div className="row">
                  {!voice.is_default && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost"
                      onClick={() => void handleSetDefault(voice.id)}
                    >
                      Set Default
                    </button>
                  )}
                  <button type="button" className="btn btn-sm btn-ghost" onClick={() => startEditing(voice)}>
                    Edit Text
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => void handleDeleteVoice(voice)}
                  >
                    Delete
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {prepVoice && (
        <VoiceEnhancerDrawer
          voice={prepVoice}
          limits={limits}
          speechAvailable={speechAvailable}
          activeJobs={activeJobs}
          isBusy={isBusy}
          onClose={() => setPrepVoiceId(null)}
          onRefresh={onRefresh}
          onJobCreated={onJobCreated}
          onError={onError}
        />
      )}
    </div>
  );
}
