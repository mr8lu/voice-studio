import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { EditRegion, StudioJob, SystemLimits, VoiceProfile, WaveformData } from "../types";
import { WaveformEditor, formatSec } from "./WaveformEditor";

interface VoiceEnhancerDrawerProps {
  voice: VoiceProfile;
  limits: SystemLimits;
  speechAvailable: boolean;
  activeJobs: StudioJob[];
  isBusy: boolean;
  onClose: () => void;
  onRefresh: () => Promise<void>;
  onJobCreated: (job: StudioJob) => void;
  onError: (msg: string) => void;
}

export function VoiceEnhancerDrawer({
  voice,
  limits,
  speechAvailable,
  activeJobs,
  isBusy,
  onClose,
  onRefresh,
  onJobCreated,
  onError,
}: VoiceEnhancerDrawerProps) {
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [cropRegions, setCropRegions] = useState<EditRegion[]>([]);
  const [refText, setRefText] = useState(voice.ref_text);
  const [autoPreparing, setAutoPreparing] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [applyingTrim, setApplyingTrim] = useState(false);
  const [reverting, setReverting] = useState(false);

  // DSP defaults (tucked cleanly inside disclosure)
  const [highpassHz, setHighpassHz] = useState(80);
  const [denoiseStrength, setDenoiseStrength] = useState(0.35);
  const [trimSilence, setTrimSilence] = useState(true);

  // Hardware-calibrated RL-LoRA defaults
  const [loraRank, setLoraRank] = useState<number>(limits.recommended_lora_rank);
  const [loraSteps, setLoraSteps] = useState<number>(limits.recommended_lora_steps);
  const [stepsDraft, setStepsDraft] = useState<string>(String(limits.recommended_lora_steps));
  const [loraLr, setLoraLr] = useState<number>(0.00015);
  const [useRl, setUseRl] = useState<boolean>(true);
  const [trainingSubmitting, setTrainingSubmitting] = useState(false);
  const [uploadingClips, setUploadingClips] = useState(false);
  const [loraScaleDraft, setLoraScaleDraft] = useState<number>(voice.lora_adapter?.scale ?? 1.0);
  const snippetFileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    setRefText(voice.ref_text);
    setLoraScaleDraft(voice.lora_adapter?.scale ?? 1.0);
  }, [voice.id, voice.ref_text, voice.lora_adapter?.scale]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let active = true;
    void api
      .voiceWaveform(voice.id, 220)
      .then((wf) => {
        if (active) setWaveform(wf);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [voice.id, voice.updated_at]);

  const activeCrop = cropRegions[0] ?? null;
  const activeDuration = activeCrop
    ? Math.max(0, activeCrop.end_sec - activeCrop.start_sec)
    : voice.duration_sec;

  const overTrainCap = voice.duration_sec > limits.max_snippet_sec;
  const activeLoraJob = activeJobs.find((j) => j.kind === "lora_train" && j.meta?.voice_id === voice.id);

  const handleAutoPrepare = async () => {
    setAutoPreparing(true);
    try {
      const res = await api.autoPrepareVoice(voice.id, { apply_dsp: true });
      setRefText(res.voice.ref_text);
      setCropRegions([]);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Auto-prepare failed.");
    } finally {
      setAutoPreparing(false);
    }
  };

  const handleTranscribeSelection = async () => {
    setTranscribing(true);
    try {
      const res = await api.transcribeVoice(voice.id, {
        start_sec: activeCrop?.start_sec ?? null,
        end_sec: activeCrop?.end_sec ?? null,
        apply: !activeCrop,
      });
      if (res.transcription.text) {
        setRefText(res.transcription.text);
      }
      if (!activeCrop) {
        await onRefresh();
      }
    } catch (err) {
      onError(err instanceof Error ? err.message : "Transcription failed.");
    } finally {
      setTranscribing(false);
    }
  };

  const handleApplyTrimAndClean = async () => {
    setApplyingTrim(true);
    try {
      const res = await api.enhanceVoiceAudio(voice.id, {
        start_sec: activeCrop?.start_sec ?? null,
        end_sec: activeCrop?.end_sec ?? null,
        highpass_hz: highpassHz,
        denoise_strength: denoiseStrength,
        trim_silence: trimSilence,
        target_rms: 0.09,
        new_ref_text: activeCrop ? null : refText.trim() || null,
        auto_transcribe: Boolean(activeCrop && speechAvailable),
      });
      setRefText(res.voice.ref_text);
      setCropRegions([]);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to trim and clean audio.");
    } finally {
      setApplyingTrim(false);
    }
  };

  const handleRevert = async () => {
    setReverting(true);
    try {
      const res = await api.revertVoiceAudio(voice.id);
      setRefText(res.voice.ref_text);
      setCropRegions([]);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to revert audio.");
    } finally {
      setReverting(false);
    }
  };

  const handleAddExtraAudio = async (file: File | null) => {
    if (!file) return;
    setUploadingClips(true);
    try {
      const form = new FormData();
      form.append("audio", file);
      form.append("label", file.name.replace(/\.[^.]+$/, ""));
      form.append("auto_split", "true");
      await api.addVoiceSnippet(voice.id, form);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to add training clip.");
    } finally {
      setUploadingClips(false);
      if (snippetFileRef.current) snippetFileRef.current.value = "";
    }
  };

  const handleDeleteSnippet = async (snippetId: string) => {
    try {
      await api.deleteVoiceSnippet(voice.id, snippetId);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to remove snippet.");
    }
  };

  const handleQueueTraining = async () => {
    setTrainingSubmitting(true);
    try {
      if (refText.trim() && refText.trim() !== voice.ref_text) {
        await api.updateVoice(voice.id, { ref_text: refText.trim() });
      }
      const safeSteps = Math.max(10, Math.min(loraSteps || limits.recommended_lora_steps, limits.max_lora_steps));
      const { job } = await api.trainVoiceLora(voice.id, {
        rank: loraRank,
        alpha: loraRank * 2,
        steps: safeSteps,
        learning_rate: loraLr,
        include_primary: true,
        use_rl: useRl,
        auto_split_long: true,
      });
      onJobCreated(job);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to queue RL-LoRA training.");
    } finally {
      setTrainingSubmitting(false);
    }
  };

  const handleToggleLora = async (enabled: boolean) => {
    try {
      await api.updateVoiceLora(voice.id, { enabled });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to toggle LoRA adapter.");
    }
  };

  const handleUpdateLoraScale = async (scale: number) => {
    setLoraScaleDraft(scale);
    try {
      await api.updateVoiceLora(voice.id, { scale });
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update LoRA blend.");
    }
  };

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Prepare and train ${voice.name}`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel">
        <header className="drawer-header">
          <div className="row-between">
            <div>
              <span className="eyebrow">Voice Setup & LoRA Training</span>
              <h2 style={{ margin: 0, fontSize: "20px", fontWeight: 670, letterSpacing: "-0.02em" }}>
                {voice.name}
              </h2>
            </div>
            <button type="button" className="btn btn-sm" onClick={onClose}>
              Done
            </button>
          </div>

          <div className="row">
            <span className={`tag mono ${overTrainCap ? "tag-warning" : "tag-success"}`}>
              {formatSec(voice.duration_sec)} (ideal {limits.ideal_min_ref_sec}-{limits.ideal_max_ref_sec}s)
            </span>
            {voice.enhanced && <span className="tag">Prepared</span>}
            {voice.lora_adapter && (
              <span className={`tag ${voice.lora_adapter.enabled ? "tag-primary" : ""}`}>
                LoRA r={voice.lora_adapter.rank} · {voice.lora_adapter.enabled ? "Active" : "Paused"}
              </span>
            )}
          </div>
        </header>

        <div className="drawer-body">
          {/* Step 1: Reference Clip & Auto-Prepare */}
          <section className="card stack" style={{ padding: "18px 20px" }}>
            <div className="row-between">
              <strong style={{ fontSize: "14px" }}>1. Reference Clip & Transcript</strong>
              <div className="row">
                {speechAvailable && (
                  <button
                    type="button"
                    className="btn btn-sm btn-accent-soft"
                    disabled={autoPreparing}
                    onClick={() => void handleAutoPrepare()}
                  >
                    {autoPreparing ? "Preparing..." : "Auto-Prepare (Best 10s + Speech)"}
                  </button>
                )}
                {voice.original_audio_filename && (
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    disabled={reverting}
                    onClick={() => void handleRevert()}
                  >
                    {reverting ? "Reverting..." : "Restore Original"}
                  </button>
                )}
              </div>
            </div>

            <WaveformEditor
              audioUrl={api.voiceAudioUrl(voice.id, voice.updated_at)}
              peaks={waveform?.peaks ?? []}
              durationSec={waveform?.duration_sec ?? voice.duration_sec}
              height={108}
              selectable
              regions={cropRegions}
              activeRegionIndex={0}
              onCreateRegion={(s, e) => setCropRegions([{ start_sec: s, end_sec: e }])}
              onSelectRegion={() => {}}
            />

            {activeCrop && (
              <div className="row-between card-subtle" style={{ padding: "10px 14px" }}>
                <span className="mono" style={{ fontSize: "12px" }}>
                  Trim selection: {formatSec(activeCrop.start_sec)} - {formatSec(activeCrop.end_sec)} (
                  {formatSec(activeDuration)})
                </span>
                <div className="row">
                  <button type="button" className="btn btn-sm btn-ghost" onClick={() => setCropRegions([])}>
                    Clear
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={applyingTrim}
                    onClick={() => void handleApplyTrimAndClean()}
                  >
                    {applyingTrim ? "Applying..." : "Apply Trim"}
                  </button>
                </div>
              </div>
            )}

            <div className="field">
              <div className="row-between">
                <label htmlFor="prep-ref-text">Spoken Transcript</label>
                {speechAvailable && (
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    disabled={transcribing}
                    onClick={() => void handleTranscribeSelection()}
                  >
                    {transcribing ? "Transcribing..." : "Auto-Detect Text"}
                  </button>
                )}
              </div>
              <textarea
                id="prep-ref-text"
                className="textarea"
                value={refText}
                onChange={(e) => setRefText(e.target.value)}
              />
            </div>

            <details className="disclosure">
              <summary>
                <span>Audio Cleanup · Defaults (High-pass {highpassHz} Hz · Denoise {Math.round(denoiseStrength * 100)}%)</span>
                <span className="mono" style={{ fontSize: "11.5px" }}>Adjust</span>
              </summary>
              <div className="disclosure-body">
                <div className="grid-2">
                  <div className="field">
                    <label htmlFor="prep-hp">High-Pass Filter (Hz)</label>
                    <input
                      id="prep-hp"
                      type="number"
                      min={0}
                      max={300}
                      step={10}
                      className="input mono"
                      value={highpassHz}
                      onChange={(e) => setHighpassHz(Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="prep-dn">Spectral Denoise (0 - 1)</label>
                    <input
                      id="prep-dn"
                      type="number"
                      min={0}
                      max={0.95}
                      step={0.05}
                      className="input mono"
                      value={denoiseStrength}
                      onChange={(e) => setDenoiseStrength(Number(e.target.value))}
                    />
                  </div>
                </div>
                <div className="row-between">
                  <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={trimSilence}
                      onChange={(e) => setTrimSilence(e.target.checked)}
                    />
                    Trim leading/trailing silence & normalize loudness
                  </label>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={applyingTrim}
                    onClick={() => void handleApplyTrimAndClean()}
                  >
                    {applyingTrim ? "Cleaning..." : "Apply Cleanup"}
                  </button>
                </div>
              </div>
            </details>
          </section>

          {/* Step 2: Multi-Clip Bank & RL-LoRA Training */}
          <section className="card stack" style={{ padding: "18px 20px" }}>
            <div className="row-between">
              <strong style={{ fontSize: "14px" }}>
                2. Multi-Clip Bank & {useRl ? "RL-LoRA" : "LoRA"} Training
              </strong>
              <div className="row">
                <span className="tag mono">
                  {1 + voice.snippets.length} clip{voice.snippets.length ? "s" : ""} ·{" "}
                  {formatSec(
                    voice.duration_sec +
                      voice.snippets.reduce((acc, s) => acc + s.duration_sec, 0),
                  )}
                </span>
                <span className="tag mono">Cap: {limits.max_lora_steps} steps</span>
              </div>
            </div>

            {overTrainCap && (
              <div className="banner banner-info">
                <span>
                  Clip is <strong className="mono">{formatSec(voice.duration_sec)}</strong> (&gt;{" "}
                  <strong className="mono">{limits.max_snippet_sec}s</strong>). Clicking{" "}
                  <strong>Auto-Prepare</strong> or <strong>Queue RL-LoRA Training</strong> automatically
                  splits it into sentence clips and adds them below.
                </span>
              </div>
            )}

            <div className="card-subtle stack" style={{ gap: "10px" }}>
              <div className="row-between">
                <span style={{ fontSize: "12.5px", color: "var(--text-secondary)" }}>
                  Clips &le; {limits.max_snippet_sec}s stay intact; longer uploads auto-split &amp; append.
                </span>
                <input
                  ref={snippetFileRef}
                  type="file"
                  accept=".wav,.mp3,.m4a,.aac,.flac,.ogg,.caf,audio/*"
                  style={{ display: "none" }}
                  onChange={(e) => void handleAddExtraAudio(e.target.files?.[0] ?? null)}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={uploadingClips}
                  onClick={() => snippetFileRef.current?.click()}
                >
                  {uploadingClips ? "Splitting & Adding..." : "+ Add Audio Clip"}
                </button>
              </div>

              {voice.snippets.length > 0 && (
                <div className="stack" style={{ gap: "6px", maxHeight: "160px", overflowY: "auto" }}>
                  {voice.snippets.map((snip) => (
                    <div
                      key={snip.id}
                      className="row-between"
                      style={{
                        fontSize: "12.5px",
                        padding: "6px 10px",
                        borderRadius: "8px",
                        background: "var(--bg-surface)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="row" style={{ gap: "6px" }}>
                          <strong>{snip.label}</strong>
                          <span className="mono" style={{ color: "var(--text-secondary)" }}>
                            {formatSec(snip.duration_sec)}
                          </span>
                        </div>
                        <div
                          style={{
                            color: "var(--text-secondary)",
                            whiteSpace: "nowrap",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                          }}
                        >
                          "{snip.text}"
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={() => void handleDeleteSnippet(snip.id)}
                        aria-label={`Remove ${snip.label}`}
                      >
                        Remove
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {voice.lora_adapter && (
              <div className="card-subtle stack" style={{ gap: "10px" }}>
                <div className="row-between">
                  <div className="row">
                    <strong style={{ fontSize: "13px" }}>
                      {voice.lora_adapter.use_rl !== false ? "RL-LoRA Adapter" : "Trained Adapter"}
                    </strong>
                    <span className="tag mono">
                      {voice.lora_adapter.snippet_count} clip{voice.lora_adapter.snippet_count !== 1 ? "s" : ""}
                    </span>
                    <span className="tag mono">Loss {voice.lora_adapter.best_loss.toFixed(4)}</span>
                    {typeof voice.lora_adapter.mean_reward === "number" && (
                      <span className="tag tag-success mono">
                        Reward {voice.lora_adapter.mean_reward.toFixed(2)}
                      </span>
                    )}
                    <span className="tag mono">{voice.lora_adapter.size_kb.toFixed(0)} KB</span>
                  </div>
                  <label className="row" style={{ fontSize: "12.5px", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={voice.lora_adapter.enabled}
                      onChange={(e) => void handleToggleLora(e.target.checked)}
                    />
                    Enabled
                  </label>
                </div>
                <div className="range-row">
                  <span style={{ fontSize: "12px", color: "var(--text-secondary)" }}>Blend</span>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={loraScaleDraft}
                    onChange={(e) => void handleUpdateLoraScale(Number(e.target.value))}
                  />
                  <span className="mono" style={{ fontSize: "12px", width: "44px", textAlign: "right" }}>
                    {Math.round(loraScaleDraft * 100)}%
                  </span>
                </div>
              </div>
            )}

            <details className="disclosure">
              <summary>
                <span>
                  Training Configuration · {useRl ? "RL Advantage Flow" : "Standard Flow"} (Rank {loraRank} ·{" "}
                  {loraSteps} steps)
                </span>
                <span className="mono" style={{ fontSize: "11.5px" }}>Adjust</span>
              </summary>
              <div className="disclosure-body">
                <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={useRl}
                    onChange={(e) => setUseRl(e.target.checked)}
                  />
                  Reinforcement Learning Advantage Flow + UCB Multi-Clip Bandit + KL Trust Region
                </label>

                <div className="grid-2">
                  <div className="field">
                    <label>Adapter Rank</label>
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
                    <label htmlFor="prep-steps">Steps (max {limits.max_lora_steps})</label>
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
                        id="prep-steps"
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
                <div className="field" style={{ maxWidth: "200px" }}>
                  <label htmlFor="prep-lr">Learning Rate</label>
                  <input
                    id="prep-lr"
                    type="number"
                    step="0.00005"
                    min={0.00001}
                    max={0.001}
                    className="input mono"
                    value={loraLr}
                    onChange={(e) => setLoraLr(Number(e.target.value))}
                  />
                </div>
              </div>
            </details>

            {activeLoraJob ? (
              <div className="banner banner-info">
                <span>{activeLoraJob.message}</span>
                <span className="mono">{activeLoraJob.elapsed_sec.toFixed(1)}s</span>
              </div>
            ) : (
              <div className="row-between">
                <span className="field-hint">
                  Trains across primary + all split clips on your local accelerator.
                </span>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={trainingSubmitting || isBusy}
                  onClick={() => void handleQueueTraining()}
                >
                  {trainingSubmitting
                    ? "Queueing..."
                    : voice.lora_adapter
                      ? "Queue RL Retrain"
                      : "Queue RL-LoRA Training"}
                </button>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
