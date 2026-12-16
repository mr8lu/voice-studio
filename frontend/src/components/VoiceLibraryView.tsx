import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { RecordingPrompt, VoiceProfile, WaveformData } from "../types";
import { WavRecorder } from "../wavRecorder";
import { WaveformEditor, formatSec } from "./WaveformEditor";

interface VoiceLibraryViewProps {
  voices: VoiceProfile[];
  prompts: RecordingPrompt[];
  onRefresh: () => Promise<void>;
  onUseVoiceInQuick: (voiceId: string) => void;
  onError: (msg: string) => void;
}

export function VoiceLibraryView({
  voices,
  prompts,
  onRefresh,
  onUseVoiceInQuick,
  onError,
}: VoiceLibraryViewProps) {
  const [waveforms, setWaveforms] = useState<Record<string, WaveformData>>({});
  const [showCreator, setShowCreator] = useState(false);
  const [inputMode, setInputMode] = useState<"record" | "upload">("record");

  // Creator form state
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [tags, setTags] = useState("");
  const [refText, setRefText] = useState(prompts[0]?.text ?? "");
  const [isDefault, setIsDefault] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);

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

  useEffect(() => {
    if (!refText && prompts.length > 0) {
      setRefText(prompts[0].text);
    }
  }, [prompts, refText]);

  useEffect(() => {
    let active = true;
    voices.forEach((v) => {
      if (waveforms[v.id]) return;
      void api
        .voiceWaveform(v.id, 140)
        .then((wf) => {
          if (active) {
            setWaveforms((prev) => ({ ...prev, [v.id]: wf }));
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
      onError(inputMode === "record" ? "Record a 6-12 second voice sample first." : "Choose an audio file first.");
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
            Manage local reference voice clones for F5-TTS. Ideal samples are 6-12 seconds of clean speech paired with an
            exact transcript. All audio stays strictly local.
          </p>
        </div>
        <button type="button" className="btn btn-primary" onClick={() => setShowCreator((s) => !s)}>
          {showCreator ? "Close Panel" : "+ New Voice Clone"}
        </button>
      </div>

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
                Upload Audio File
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
              <label htmlFor="voice-file">Audio File (WAV, M4A, MP3, FLAC, OGG, AIFF - normalized to 24kHz mono WAV)</label>
              <input
                id="voice-file"
                type="file"
                className="input"
                accept=".wav,.mp3,.m4a,.flac,.ogg,.aif,.aiff,.webm,audio/*"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
              />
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
          const wf = waveforms[voice.id];
          const isEditing = editingVoiceId === voice.id;
          return (
            <article key={voice.id} className="card stack">
              <div className="row-between">
                <div className="row">
                  <h2 style={{ margin: 0, fontSize: "17px" }}>{voice.name}</h2>
                  {voice.is_default && <span className="tag tag-primary">Default</span>}
                </div>
                <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                  {formatSec(voice.duration_sec)} · {(voice.sample_rate / 1000).toFixed(1)} kHz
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
                audioUrl={api.voiceAudioUrl(voice.id)}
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
    </div>
  );
}
