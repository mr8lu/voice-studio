import { useEffect, useState } from "react";
import { api } from "../api";
import type { AudioTake, StudioJob, SystemLimits, VoiceProfile } from "../types";
import { formatSec } from "./WaveformEditor";

interface QuickGenerateViewProps {
  voices: VoiceProfile[];
  takes: AudioTake[];
  limits: SystemLimits;
  initialVoiceId: string | null;
  onJobCreated: (job: StudioJob) => void;
  onOpenFineTuner: (takeId: string) => void;
  onDeleteTake: (takeId: string) => Promise<void>;
  onError: (msg: string) => void;
  isBusy: boolean;
}

export function QuickGenerateView({
  voices,
  takes,
  limits,
  initialVoiceId,
  onJobCreated,
  onOpenFineTuner,
  onDeleteTake,
  onError,
  isBusy,
}: QuickGenerateViewProps) {
  const defaultVoice = voices.find((v) => v.is_default) ?? voices[0];
  const [voiceId, setVoiceId] = useState(initialVoiceId ?? defaultVoice?.id ?? "");
  const [text, setText] = useState("");
  const [label, setLabel] = useState("");
  const [speed, setSpeed] = useState(1.0);
  const [nfeStep, setNfeStep] = useState(24);
  const [seedInput, setSeedInput] = useState("42");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (initialVoiceId) {
      setVoiceId(initialVoiceId);
    } else if (!voiceId && defaultVoice) {
      setVoiceId(defaultVoice.id);
    }
  }, [initialVoiceId, defaultVoice, voiceId]);

  const selectedVoice = voices.find((v) => v.id === voiceId) ?? null;
  const voiceExceedsCap = selectedVoice ? selectedVoice.duration_sec > limits.max_safe_ref_sec : false;

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!voiceId) {
      onError("Select a voice from your library first.");
      return;
    }
    if (!text.trim()) {
      onError("Enter spoken text to synthesize.");
      return;
    }
    setSubmitting(true);
    try {
      const parsedSeed = seedInput.trim() === "" ? null : Number(seedInput);
      const { job } = await api.generate({
        voice_id: voiceId,
        text: text.trim(),
        speed,
        nfe_step: nfeStep,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : null,
        label: label.trim() || "Quick Take",
      });
      onJobCreated(job);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to start synthesis.");
    } finally {
      setSubmitting(false);
    }
  };

  const quickTakes = takes.filter((t) => !t.project_id).slice(0, 12);

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <span className="eyebrow">Synthesis</span>
          <h1 className="page-title">Quick Generate</h1>
          <p className="page-subtitle">
            Synthesize standalone lines with any voice in your library. Open any take in Enhance Words for word-level
            precision polish.
          </p>
        </div>
      </div>

      {voiceExceedsCap && selectedVoice && (
        <div className="banner banner-warning" role="alert">
          <span>
            <strong>{selectedVoice.name}</strong> is{" "}
            <strong className="mono">{formatSec(selectedVoice.duration_sec)}</strong>, above your hardware safe
            reference limit (<strong className="mono">{limits.max_safe_ref_sec}s</strong>). Run Auto-Prepare on the
            Voices tab before generating.
          </span>
        </div>
      )}

      <form className="card stack" onSubmit={(e) => void handleGenerate(e)}>
        <div className="grid-2">
          <div className="field">
            <label htmlFor="qg-voice">Voice</label>
            <select
              id="qg-voice"
              className="select"
              value={voiceId}
              onChange={(e) => setVoiceId(e.target.value)}
            >
              {voices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name} ({formatSec(v.duration_sec)})
                  {v.is_default ? " · Default" : ""}
                  {v.lora_adapter?.enabled ? " · LoRA" : ""}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="qg-label">Label (optional)</label>
            <input
              id="qg-label"
              className="input"
              placeholder="e.g. 80s Promo Hook"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="qg-text">Spoken Script</label>
          <textarea
            id="qg-text"
            className="textarea"
            style={{ minHeight: "108px" }}
            placeholder="Write the exact line you want spoken..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            required
          />
        </div>

        <details className="disclosure">
          <summary>
            <span>Configuration · Defaults ({nfeStep} steps · {speed.toFixed(2)}x speed)</span>
            <span className="mono" style={{ fontSize: "11.5px" }}>Adjust</span>
          </summary>
          <div className="disclosure-body">
            <div className="row" style={{ gap: "18px" }}>
              <div className="field">
                <label>Quality Preset</label>
                <div className="segmented">
                  {[
                    { label: "Fast (16)", steps: 16 },
                    { label: "Balanced (24)", steps: 24 },
                    { label: "Studio (32)", steps: 32 },
                  ].map((preset) => (
                    <button
                      key={preset.steps}
                      type="button"
                      className={nfeStep === preset.steps ? "active" : ""}
                      onClick={() => setNfeStep(preset.steps)}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field" style={{ width: "96px" }}>
                <label htmlFor="qg-speed">Speed</label>
                <input
                  id="qg-speed"
                  type="number"
                  step="0.05"
                  min={0.5}
                  max={2.0}
                  className="input mono"
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                />
              </div>

              <div className="field" style={{ width: "108px" }}>
                <label htmlFor="qg-seed">Seed</label>
                <input
                  id="qg-seed"
                  className="input mono"
                  placeholder="Random"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                />
              </div>
            </div>
          </div>
        </details>

        <div className="row-between">
          <span className="field-hint">
            {selectedVoice?.lora_adapter?.enabled
              ? `Using trained LoRA adapter (${Math.round(selectedVoice.lora_adapter.scale * 100)}% blend)`
              : "Zero-shot voice cloning active"}
          </span>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={submitting || isBusy || voices.length === 0 || voiceExceedsCap}
          >
            {submitting ? "Queueing..." : "Generate Audio"}
          </button>
        </div>
      </form>

      <section className="card stack">
        <div className="row-between">
          <h2 style={{ margin: 0, fontSize: "15px", fontWeight: 650 }}>Recent Takes ({quickTakes.length})</h2>
          <span className="field-hint">Select Enhance Words on any take to refine individual phrases</span>
        </div>
        {quickTakes.length === 0 ? (
          <p style={{ margin: 0, fontSize: "13.5px", color: "var(--text-secondary)" }}>
            No standalone takes yet. Generate a clip above to preview it here.
          </p>
        ) : (
          <div className="stack" style={{ gap: "12px" }}>
            {quickTakes.map((take) => (
              <div key={take.id} className="card-subtle stack" style={{ gap: "10px" }}>
                <div className="row-between">
                  <div className="row">
                    <strong style={{ fontSize: "13.5px" }}>{take.label || take.id}</strong>
                    <span className="tag mono">{formatSec(take.duration_sec)}</span>
                    <span className="tag mono">Seed {take.seed}</span>
                    {take.source_take_id && <span className="tag tag-region">Word-Enhanced</span>}
                  </div>
                  <div className="row">
                    <button
                      type="button"
                      className="btn btn-sm btn-accent-soft"
                      onClick={() => onOpenFineTuner(take.id)}
                    >
                      Enhance Words
                    </button>
                    <a className="btn btn-sm" href={api.takeAudioUrl(take.id)} download={`${take.id}.wav`}>
                      WAV
                    </a>
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost"
                      onClick={() => void onDeleteTake(take.id)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
                <div style={{ fontSize: "13.5px", color: "var(--text-secondary)", lineHeight: 1.5 }}>{take.text}</div>
                <audio controls src={api.takeAudioUrl(take.id)} style={{ width: "100%", height: "34px" }} />
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
