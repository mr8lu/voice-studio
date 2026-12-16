import { useEffect, useState } from "react";
import { api } from "../api";
import type { AudioTake, StudioJob, VoiceProfile } from "../types";
import { formatSec } from "./WaveformEditor";

interface QuickGenerateViewProps {
  voices: VoiceProfile[];
  takes: AudioTake[];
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

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!voiceId) {
      onError("Select a voice clone from your library first.");
      return;
    }
    if (!text.trim()) {
      onError("Enter text to synthesize.");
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
          <h1 className="page-title">Quick Generate</h1>
          <p className="page-subtitle">
            Synthesize standalone lines with any voice from your library. Open any generated take in the Word Fine-Tuner
            to polish individual words.
          </p>
        </div>
      </div>

      <form className="card stack" onSubmit={(e) => void handleGenerate(e)}>
        <div className="grid-2">
          <div className="field">
            <label htmlFor="qg-voice">Voice Clone</label>
            <select
              id="qg-voice"
              className="select"
              value={voiceId}
              onChange={(e) => setVoiceId(e.target.value)}
            >
              {voices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name} {v.is_default ? "(Default)" : ""}
                  {v.lora_adapter?.enabled ? " [LoRA Active]" : ""}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="qg-label">Take Label (optional)</label>
            <input
              id="qg-label"
              className="input"
              placeholder="e.g. Intro Hook v1"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="qg-text">Spoken Text</label>
          <textarea
            id="qg-text"
            className="textarea"
            style={{ minHeight: "100px" }}
            placeholder="Type the line you want your cloned voice to speak..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            required
          />
        </div>

        <div className="row-between">
          <div className="row">
            <div className="field">
              <label>Quality / Speed Preset</label>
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

            <div className="field" style={{ width: "92px" }}>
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

            <div className="field" style={{ width: "100px" }}>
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

          <button type="submit" className="btn btn-primary" disabled={submitting || isBusy || voices.length === 0}>
            {submitting ? "Queueing..." : "Generate Audio"}
          </button>
        </div>
      </form>

      <section className="card stack">
        <h2 style={{ margin: 0, fontSize: "16px" }}>Recent Quick Takes ({quickTakes.length})</h2>
        {quickTakes.length === 0 ? (
          <p style={{ margin: 0, fontSize: "13px", color: "var(--text-secondary)" }}>
            No standalone takes yet. Generate one above, or view your Monologue #1 takes inside Script Studio & Word
            Fine-Tuner.
          </p>
        ) : (
          <div className="stack" style={{ gap: "10px" }}>
            {quickTakes.map((take) => (
              <div key={take.id} className="card-subtle stack" style={{ gap: "8px" }}>
                <div className="row-between">
                  <div className="row">
                    <strong style={{ fontSize: "13px" }}>{take.label || take.id}</strong>
                    <span className="tag mono">{formatSec(take.duration_sec)}</span>
                    <span className="tag mono">Seed {take.seed}</span>
                    {take.source_take_id && <span className="tag tag-region">Word-Tuned</span>}
                  </div>
                  <div className="row">
                    <button
                      type="button"
                      className="btn btn-sm btn-accent-soft"
                      onClick={() => onOpenFineTuner(take.id)}
                    >
                      Fine-Tune Words
                    </button>
                    <a className="btn btn-sm" href={api.takeAudioUrl(take.id)} download={`${take.id}.wav`}>
                      Download WAV
                    </a>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={() => void onDeleteTake(take.id)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
                <div style={{ fontSize: "13px", color: "var(--text-secondary)" }}>{take.text}</div>
                <audio controls src={api.takeAudioUrl(take.id)} style={{ width: "100%", height: "34px" }} />
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
