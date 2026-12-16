import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type {
  AudioConversion,
  RecordingPrompt,
  StudioJob,
  VoiceProfile,
  WaveformData,
} from "../types";
import { WavRecorder } from "../wavRecorder";
import { VoiceEnhancerDrawer } from "./VoiceEnhancerDrawer";
import { WaveformEditor, formatSec } from "./WaveformEditor";

interface VoiceLibraryViewProps {
  voices: VoiceProfile[];
  prompts: RecordingPrompt[];
  activeJobs: StudioJob[];
  isBusy: boolean;
  onRefresh: () => Promise<void>;
  onJobCreated: (job: StudioJob) => void;
  onUseVoiceInQuick: (voiceId: string) => void;
  onError: (msg: string) => void;
}

export function VoiceLibraryView({
  voices,
  prompts,
  activeJobs,
  isBusy,
  onRefresh,
  onJobCreated,
  onUseVoiceInQuick,
  onError,
}: VoiceLibraryViewProps) {
  const [waveforms, setWaveforms] = useState<Record<string, { stamp: string; data: WaveformData }>>({});
  const [showCreator, setShowCreator] = useState(false);
  const [showConverter, setShowConverter] = useState(false);
  const [inputMode, setInputMode] = useState<"record" | "upload">("record");
  const [enhancingVoiceId, setEnhancingVoiceId] = useState<string | null>(null);

  // Quick iOS .m4a -> .wav Converter state
  const [convDragOver, setConvDragOver] = useState(false);
  const [converting, setConverting] = useState(false);
  const [conversion, setConversion] = useState<AudioConversion | null>(null);
  const [convertedSourceFile, setConvertedSourceFile] = useState<File | null>(null);
  const convInputRef = useRef<HTMLInputElement | null>(null);

  // Creator form state
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [tags, setTags] = useState("");
  const [refText, setRefText] = useState(prompts[0]?.text ?? "");
  const [isDefault, setIsDefault] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadDragOver, setUploadDragOver] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);

  // Recorder state
  const recorderRef = useRef<WavRecorder | null>(null);
  const [recording, setRecording] = useState(false);
  const [recLevel, setRecLevel] = useState(0);
  const [recElapsed, setRecElapsed] = useState(0);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);

  // Inline edit state
  const [editingVoiceId, setEditingVoiceId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editRefText, setEditRefText] = useState("");
  const [editTags, setEditTags] = useState("");
  const [editDescription, setEditDescription] = useState("");

  const enhancingVoice = useMemo(
    () => voices.find((v) => v.id === enhancingVoiceId) ?? null,
    [voices, enhancingVoiceId],
  );

  useEffect(() => {
    if (!refText && prompts.length > 0) {
      setRefText(prompts[0].text);
    }
  }, [prompts, refText]);

  useEffect(() => {
    let active = true;
    voices.forEach((v) => {
      const stamp = `${v.updated_at}:${v.duration_sec}`;
      if (waveforms[v.id]?.stamp === stamp) return;
      void api
        .voiceWaveform(v.id, 140)
        .then((wf) => {
          if (active) {
            setWaveforms((prev) => ({ ...prev, [v.id]: { stamp, data: wf } }));
          }
        })
        .catch(() => {
          // ignore waveform fetch failure
        });
    });
    return () => {
      active = false;
    };
  }, [voices, waveforms]);

  useEffect(() => {
    return () => {
      if (recordedUrl) URL.revokeObjectURL(recordedUrl);
    };
  }, [recordedUrl]);

  const handleConvertFile = async (file: File) => {
    setConverting(true);
    try {
      const res = await api.convertAudio(file);
      setConversion(res.conversion);
      setConvertedSourceFile(file);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to convert audio file to WAV.");
    } finally {
      setConverting(false);
    }
  };

  const handleUseConversionAsNewVoice = () => {
    if (!conversion || !convertedSourceFile) return;
    const stem = conversion.download_name.replace(/\.wav$/i, "").replace(/[_-]+/g, " ");
    setName(stem || "iOS Voice Memo");
    setInputMode("upload");
    setUploadFile(convertedSourceFile);
    setShowCreator(true);
    setShowConverter(false);
  };

  const startRecording = async () => {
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
      onError(err instanceof Error ? err.message : "Failed to access microphone.");
    }
  };

  const stopRecording = async () => {
    const rec = recorderRef.current;
    if (!rec) return;
    try {
      const { blob } = await rec.stop();
      setRecording(false);
      setRecLevel(0);
      setRecordedBlob(blob);
      setRecordedUrl(URL.createObjectURL(blob));
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to stop recording.");
    }
  };

  const handleCreateVoice = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = name.trim();
    const cleanRef = refText.trim();
    if (!cleanName || !cleanRef) {
      onError("Voice name and exact reference transcript are required.");
      return;
    }

    const audioPayload =
      inputMode === "record"
        ? recordedBlob
          ? new File([recordedBlob], `${cleanName.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.wav`, {
              type: "audio/wav",
            })
          : null
        : uploadFile;

    if (!audioPayload) {
      onError(inputMode === "record" ? "Record a 6-12 second voice sample first." : "Drop or choose an audio file first.");
      return;
    }

    setSubmitting(true);
    try {
      const form = new FormData();
      form.append("name", cleanName);
      form.append("ref_text", cleanRef);
      form.append("description", description.trim());
      form.append("tags", tags.trim());
      form.append("is_default", String(isDefault));
      form.append("audio", audioPayload);

      await api.createVoice(form);
      setName("");
      setDescription("");
      setTags("");
      setUploadFile(null);
      setRecordedBlob(null);
      if (recordedUrl) {
        URL.revokeObjectURL(recordedUrl);
        setRecordedUrl(null);
      }
      setShowCreator(false);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to save voice profile.");
    } finally {
      setSubmitting(false);
    }
  };

  const startEditing = (voice: VoiceProfile) => {
    setEditingVoiceId(voice.id);
    setEditName(voice.name);
    setEditRefText(voice.ref_text);
    setEditTags(voice.tags.join(", "));
    setEditDescription(voice.description);
  };

  const saveEdit = async (voiceId: string) => {
    try {
      await api.updateVoice(voiceId, {
        name: editName.trim(),
        ref_text: editRefText.trim(),
        description: editDescription.trim(),
        tags: editTags
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
      });
      setEditingVoiceId(null);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update voice.");
    }
  };

  const handleSetDefault = async (voiceId: string) => {
    try {
      await api.updateVoice(voiceId, { is_default: true });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update default voice.");
    }
  };

  const handleDelete = async (voice: VoiceProfile) => {
    if (!window.confirm(`Delete voice "${voice.name}" from your local library?`)) return;
    try {
      await api.deleteVoice(voice.id);
      if (enhancingVoiceId === voice.id) setEnhancingVoiceId(null);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to delete voice.");
    }
  };

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Voice Library</h1>
          <p className="page-subtitle">
            Manage local reference voice clones for F5-TTS. Click <strong>Enhance</strong> on any voice to crop 6-11s,
            denoise, bank iOS .m4a snippets, or train a custom LoRA voice adapter.
          </p>
        </div>
        <div className="row">
          <button
            type="button"
            className="btn"
            onClick={() => setShowConverter((s) => !s)}
          >
            {showConverter ? "Close Converter" : "iOS .m4a -> .wav"}
          </button>
          <button type="button" className="btn btn-primary" onClick={() => setShowCreator((s) => !s)}>
            {showCreator ? "Close Panel" : "+ New Voice Clone"}
          </button>
        </div>
      </div>

      {showConverter && (
        <section className="card stack" aria-label="iOS Voice Memo to WAV Converter">
          <div className="row-between">
            <div>
              <h2 style={{ margin: 0, fontSize: "17px" }}>iOS .m4a -&gt; Studio .wav Converter</h2>
              <p style={{ margin: "4px 0 0", fontSize: "13px", color: "var(--text-secondary)" }}>
                Drop an iPhone Voice Memo (.m4a, .caf, .aac) or any audio clip to convert locally into 24 kHz 16-bit
                mono WAV ready for F5-TTS.
              </p>
            </div>
            <button type="button" className="btn btn-sm" onClick={() => setShowConverter(false)}>
              Hide
            </button>
          </div>

          <div
            className={`dropzone${convDragOver ? " drag-over" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setConvDragOver(true);
            }}
            onDragLeave={() => setConvDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setConvDragOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleConvertFile(f);
            }}
            onClick={() => convInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                convInputRef.current?.click();
              }
            }}
          >
            <input
              ref={convInputRef}
              type="file"
              accept=".m4a,.caf,.aac,.wav,.mp3,.flac,.ogg,.aif,.aiff,.webm,audio/*"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleConvertFile(f);
              }}
            />
            <div className="dropzone-title">
              {converting
                ? "Converting locally via macOS afconvert..."
                : "Drag & drop an iPhone Voice Memo (.m4a) here, or click to choose"}
            </div>
            <div className="dropzone-hint">
              Outputs clean 24 kHz 16-bit mono PCM WAV. 100% local - files never leave your Mac.
            </div>
          </div>

          {conversion && (
            <div className="card-subtle stack">
              <div className="row-between">
                <div className="row">
                  <strong style={{ fontSize: "14px" }}>{conversion.download_name}</strong>
                  <span className="tag tag-success">24.0 kHz Mono WAV</span>
                  <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                    {formatSec(conversion.duration_sec)} · {Math.round(conversion.size_bytes / 1024)} KB
                  </span>
                </div>
                <div className="row">
                  <a
                    className="btn btn-sm btn-primary"
                    href={api.convertedDownloadUrl(conversion.id)}
                    download={conversion.download_name}
                  >
                    Download .wav
                  </a>
                  <button
                    type="button"
                    className="btn btn-sm btn-accent-soft"
                    onClick={handleUseConversionAsNewVoice}
                  >
                    Use as New Voice Clone
                  </button>
                </div>
              </div>

              <WaveformEditor
                audioUrl={api.convertedAudioUrl(conversion.id)}
                peaks={conversion.waveform.peaks}
                durationSec={conversion.duration_sec}
                height={58}
              />
            </div>
          )}
        </section>
      )}

      {showCreator && (
        <form className="card stack" onSubmit={(e) => void handleCreateVoice(e)}>
          <div className="row-between">
            <h2 style={{ margin: 0, fontSize: "17px" }}>Add Voice Clone to Library</h2>
            <div className="segmented" role="tablist" aria-label="Voice capture mode">
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === "record"}
                className={inputMode === "record" ? "active" : ""}
                onClick={() => setInputMode("record")}
              >
                Record with Mic
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === "upload"}
                className={inputMode === "upload" ? "active" : ""}
                onClick={() => setInputMode("upload")}
              >
                Upload / Drop .m4a
              </button>
            </div>
          </div>

          <div className="grid-2">
            <div className="field">
              <label htmlFor="voice-name">Voice Name</label>
              <input
                id="voice-name"
                className="input"
                placeholder="e.g. Studio Narrator, Warm Conversational"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            </div>

            <div className="field">
              <label htmlFor="voice-tags">Tags (comma-separated)</label>
              <input
                id="voice-tags"
                className="input"
                placeholder="Monologue, Calm, Narration"
                value={tags}
                onChange={(e) => setTags(e.target.value)}
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="voice-desc">Notes / Delivery Style (optional)</label>
            <input
              id="voice-desc"
              className="input"
              placeholder="Close-mic quiet room, calm measured cadence"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </div>

          {inputMode === "record" ? (
            <div className="card-subtle stack">
              <div className="row-between">
                <strong style={{ fontSize: "13px" }}>Guided Calibration Script (8-12s target)</strong>
                <div className="row">
                  {prompts.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setRefText(p.text)}
                    >
                      {p.title}
                    </button>
                  ))}
                </div>
              </div>

              <p style={{ margin: 0, fontSize: "14px", lineHeight: 1.5, color: "var(--text-primary)" }}>
                “{refText || "Type your reference transcript below, then read it clearly into your microphone."}”
              </p>

              <div className="row-between">
                <div className="row">
                  {!recording ? (
                    <button type="button" className="btn btn-primary" onClick={() => void startRecording()}>
                      Start Recording
                    </button>
                  ) : (
                    <button type="button" className="btn btn-danger" onClick={() => void stopRecording()}>
                      Stop Recording ({formatSec(recElapsed)})
                    </button>
                  )}
                  <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                    {recording ? "Capturing 16-bit mono WAV..." : recordedBlob ? "Clip captured" : "Ready"}
                  </span>
                </div>
              </div>

              <div className="meter-track" aria-label="Microphone input level">
                <div className="meter-fill" style={{ width: `${Math.round(recLevel * 100)}%` }} />
              </div>

              {recordedUrl && (
                <div className="row">
                  <audio controls src={recordedUrl} style={{ width: "100%", height: "36px" }} />
                </div>
              )}
            </div>
          ) : (
            <div className="field">
              <label htmlFor="voice-file">
                Audio File (Drag &amp; drop iOS .m4a, .caf, .aac, .wav, .mp3, .flac - auto-normalized to 24 kHz WAV)
              </label>
              <div
                className={`dropzone${uploadDragOver ? " drag-over" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setUploadDragOver(true);
                }}
                onDragLeave={() => setUploadDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setUploadDragOver(false);
                  const f = e.dataTransfer.files?.[0];
                  if (f) {
                    setUploadFile(f);
                    if (!name.trim()) {
                      setName(f.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "));
                    }
                  }
                }}
                onClick={() => uploadInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    uploadInputRef.current?.click();
                  }
                }}
              >
                <input
                  id="voice-file"
                  ref={uploadInputRef}
                  type="file"
                  accept=".m4a,.caf,.aac,.wav,.mp3,.flac,.ogg,.aif,.aiff,.webm,audio/*"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    setUploadFile(f);
                    if (f && !name.trim()) {
                      setName(f.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "));
                    }
                  }}
                />
                <div className="dropzone-title">
                  {uploadFile
                    ? `Selected: ${uploadFile.name}`
                    : "Drop an iOS Voice Memo (.m4a) or audio file here, or click to browse"}
                </div>
                <div className="dropzone-hint">
                  Automatically converts to 24 kHz 16-bit mono WAV on import
                </div>
              </div>
            </div>
          )}

          <div className="field">
            <label htmlFor="voice-ref-text">Exact Reference Transcript (must match spoken words)</label>
            <textarea
              id="voice-ref-text"
              className="textarea"
              value={refText}
              onChange={(e) => setRefText(e.target.value)}
              required
            />
          </div>

          <div className="row-between">
            <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={isDefault}
                onChange={(e) => setIsDefault(e.target.checked)}
              />
              Set as default studio voice
            </label>

            <div className="row">
              <button type="button" className="btn" onClick={() => setShowCreator(false)}>
                Cancel
              </button>
              <button type="submit" className="btn btn-primary" disabled={submitting}>
                {submitting ? "Saving..." : "Save Voice Clone"}
              </button>
            </div>
          </div>
        </form>
      )}

      <div className="grid-2">
        {voices.map((voice) => {
          const wf = waveforms[voice.id]?.data;
          const isEditing = editingVoiceId === voice.id;
          return (
            <article key={voice.id} className="card stack">
              <div className="row-between">
                <div className="row">
                  <h2 style={{ margin: 0, fontSize: "17px" }}>{voice.name}</h2>
                  {voice.is_default && <span className="tag tag-primary">Default</span>}
                  {voice.enhanced && <span className="tag tag-success">Cleaned</span>}
                  {voice.lora_adapter && (
                    <span className={`tag ${voice.lora_adapter.enabled ? "tag-primary" : "tag-warning"}`}>
                      {voice.lora_adapter.enabled
                        ? `LoRA ${voice.lora_adapter.scale.toFixed(2)}x`
                        : "LoRA Off"}
                    </span>
                  )}
                </div>
                <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                  {formatSec(voice.duration_sec)} · {(voice.sample_rate / 1000).toFixed(1)} kHz
                  {voice.snippets.length > 0 ? ` · +${voice.snippets.length} clip${voice.snippets.length === 1 ? "" : "s"}` : ""}
                </span>
              </div>

              {voice.description && !isEditing && (
                <p style={{ margin: 0, fontSize: "13px", color: "var(--text-secondary)" }}>
                  {voice.description}
                </p>
              )}

              {voice.tags.length > 0 && !isEditing && (
                <div className="row">
                  {voice.tags.map((tag) => (
                    <span key={tag} className="tag">
                      {tag}
                    </span>
                  ))}
                </div>
              )}

              <WaveformEditor
                audioUrl={api.voiceAudioUrl(voice.id, voice.updated_at)}
                peaks={wf?.peaks ?? []}
                durationSec={voice.duration_sec}
                height={62}
              />

              {isEditing ? (
                <div className="stack card-subtle">
                  <div className="field">
                    <label htmlFor={`edit-name-${voice.id}`}>Name</label>
                    <input
                      id={`edit-name-${voice.id}`}
                      name="voiceName"
                      className="input"
                      value={editName}
                      onChange={(e) => setEditName(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor={`edit-desc-${voice.id}`}>Description</label>
                    <input
                      id={`edit-desc-${voice.id}`}
                      name="voiceDescription"
                      className="input"
                      value={editDescription}
                      onChange={(e) => setEditDescription(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor={`edit-tags-${voice.id}`}>Tags</label>
                    <input
                      id={`edit-tags-${voice.id}`}
                      name="voiceTags"
                      className="input"
                      value={editTags}
                      onChange={(e) => setEditTags(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor={`edit-ref-${voice.id}`}>Reference Transcript</label>
                    <textarea
                      id={`edit-ref-${voice.id}`}
                      name="voiceRefText"
                      className="textarea"
                      value={editRefText}
                      onChange={(e) => setEditRefText(e.target.value)}
                    />
                  </div>
                  <div className="row">
                    <button type="button" className="btn btn-sm btn-primary" onClick={() => void saveEdit(voice.id)}>
                      Save Changes
                    </button>
                    <button type="button" className="btn btn-sm" onClick={() => setEditingVoiceId(null)}>
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <div className="card-subtle" style={{ fontSize: "13px", lineHeight: 1.45 }}>
                  <div style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-muted)", marginBottom: "4px" }}>
                    REFERENCE TRANSCRIPT
                  </div>
                  {voice.ref_text}
                </div>
              )}

              <div className="row-between">
                <div className="row">
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    onClick={() => setEnhancingVoiceId(voice.id)}
                  >
                    Enhance
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-accent-soft"
                    onClick={() => onUseVoiceInQuick(voice.id)}
                  >
                    Generate Speech
                  </button>
                  {!voice.is_default && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => void handleSetDefault(voice.id)}
                    >
                      Set Default
                    </button>
                  )}
                  <button type="button" className="btn btn-sm" onClick={() => startEditing(voice)}>
                    Edit
                  </button>
                </div>

                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  onClick={() => void handleDelete(voice)}
                >
                  Delete
                </button>
              </div>
            </article>
          );
        })}
      </div>

      {enhancingVoice && (
        <VoiceEnhancerDrawer
          voice={enhancingVoice}
          prompts={prompts}
          activeJobs={activeJobs}
          isBusy={isBusy}
          onClose={() => setEnhancingVoiceId(null)}
          onRefresh={onRefresh}
          onJobCreated={onJobCreated}
          onError={onError}
        />
      )}
    </div>
  );
}
