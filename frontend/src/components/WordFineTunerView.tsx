import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { AudioTake, EditRegion, StudioJob, VoiceProfile, WaveformData } from "../types";
import { WaveformEditor, formatSec } from "./WaveformEditor";

interface WordFineTunerViewProps {
  takes: AudioTake[];
  voices: VoiceProfile[];
  selectedTakeId: string | null;
  onSelectTake: (takeId: string) => void;
  onJobCreated: (job: StudioJob) => void;
  onError: (msg: string) => void;
  isBusy: boolean;
}

export function WordFineTunerView({
  takes,
  voices,
  selectedTakeId,
  onSelectTake,
  onJobCreated,
  onError,
  isBusy,
}: WordFineTunerViewProps) {
  const voiceMap = useMemo(() => new Map(voices.map((v) => [v.id, v])), [voices]);
  const selectedTake = useMemo(
    () => takes.find((t) => t.id === selectedTakeId) ?? takes[0] ?? null,
    [takes, selectedTakeId],
  );

  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [regions, setRegions] = useState<EditRegion[]>([]);
  const [activeRegionIdx, setActiveRegionIdx] = useState(0);
  const [targetText, setTargetText] = useState("");
  const [nfeStep, setNfeStep] = useState(24);
  const [cfgStrength, setCfgStrength] = useState(2.0);
  const [seedInput, setSeedInput] = useState("");
  const [promoteToChunk, setPromoteToChunk] = useState(true);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!selectedTake) {
      setWaveform(null);
      setRegions([]);
      setTargetText("");
      return;
    }
    setTargetText(selectedTake.text);
    setRegions([]);
    setActiveRegionIdx(0);
    setSeedInput("");

    let active = true;
    void api
      .takeWaveform(selectedTake.id, 300)
      .then((wf) => {
        if (active) setWaveform(wf);
      })
      .catch((err) => {
        if (active) onError(err instanceof Error ? err.message : "Failed to load waveform.");
      });
    return () => {
      active = false;
    };
  }, [selectedTake?.id]);

  // Related revisions (parent or siblings sharing the same source/chunk)
  const relatedRevisions = useMemo(() => {
    if (!selectedTake) return [];
    const rootId = selectedTake.source_take_id ?? selectedTake.id;
    return takes.filter((t) => {
      if (selectedTake.chunk_id && t.chunk_id === selectedTake.chunk_id) return true;
      return t.id === rootId || t.source_take_id === rootId || t.source_take_id === selectedTake.id;
    });
  }, [takes, selectedTake]);

  const handleCreateRegion = (startSec: number, endSec: number) => {
    setRegions((prev) => {
      const next = [...prev, { start_sec: startSec, end_sec: endSec, fix_duration_sec: null }].sort(
        (a, b) => a.start_sec - b.start_sec,
      );
      const idx = next.findIndex((r) => r.start_sec === startSec && r.end_sec === endSec);
      setActiveRegionIdx(Math.max(0, idx));
      return next;
    });
  };

  const updateRegion = (idx: number, patch: Partial<EditRegion>) => {
    setRegions((prev) => prev.map((r, i) => (i === idx ? { ...r, ...patch } : r)));
  };

  const removeRegion = (idx: number) => {
    setRegions((prev) => {
      const next = prev.filter((_, i) => i !== idx);
      setActiveRegionIdx((cur) => Math.max(0, Math.min(cur, next.length - 1)));
      return next;
    });
  };

  const handleSubmitEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedTake) return;
    if (regions.length === 0) {
      onError("Drag across the waveform to highlight at least one word span before fine-tuning.");
      return;
    }
    const cleanText = targetText.trim();
    if (!cleanText) {
      onError("Target transcript cannot be empty.");
      return;
    }
    setSubmitting(true);
    try {
      const parsedSeed = seedInput.trim() === "" ? null : Number(seedInput);
      const { job } = await api.fineTuneTake(selectedTake.id, {
        target_text: cleanText,
        regions,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : null,
        cfg_strength: cfgStrength,
        nfe_step: nfeStep,
        promote_to_chunk: promoteToChunk,
      });
      onJobCreated(job);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to start word fine-tuning.");
    } finally {
      setSubmitting(false);
    }
  };

  if (!selectedTake) {
    return (
      <div className="stack">
        <div className="page-header">
          <div>
            <h1 className="page-title">Word Fine-Tuner</h1>
            <p className="page-subtitle">
              No audio takes available yet. Generate a clip in Quick Generate or Script Studio first, then highlight any
              word to seamlessly re-synthesize it in place.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const voice = voiceMap.get(selectedTake.voice_id);

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Word Fine-Tuner</h1>
          <p className="page-subtitle">
            Drag directly across the waveform to highlight any mispronounced word or phrase. F5-TTS will mask and
            infill only the highlighted span while keeping the surrounding voice, breath, and pacing intact.
          </p>
        </div>

        <div className="field" style={{ minWidth: "280px" }}>
          <label htmlFor="ft-take-select">Active Audio Take</label>
          <select
            id="ft-take-select"
            className="select"
            value={selectedTake.id}
            onChange={(e) => onSelectTake(e.target.value)}
          >
            {takes.map((t) => (
              <option key={t.id} value={t.id}>
                {t.label || t.id} ({formatSec(t.duration_sec)}) - {t.text.slice(0, 42)}
                {t.text.length > 42 ? "..." : ""}
              </option>
            ))}
          </select>
        </div>
      </div>

      <form className="card stack" onSubmit={(e) => void handleSubmitEdit(e)}>
        <div className="row-between">
          <div className="row">
            <strong>{selectedTake.label || selectedTake.id}</strong>
            {voice && <span className="tag tag-primary">{voice.name}</span>}
            {selectedTake.source_take_id && <span className="tag tag-region">Word-Tuned Revision</span>}
          </div>
          <div className="row">
            <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
              Seed {selectedTake.seed} · {selectedTake.nfe_step} steps
            </span>
            <a className="btn btn-sm" href={api.takeAudioUrl(selectedTake.id)} download={`${selectedTake.id}.wav`}>
              Download WAV
            </a>
          </div>
        </div>

        <WaveformEditor
          audioUrl={api.takeAudioUrl(selectedTake.id)}
          peaks={waveform?.peaks ?? []}
          durationSec={waveform?.duration_sec ?? selectedTake.duration_sec}
          height={132}
          selectable
          regions={regions}
          activeRegionIndex={activeRegionIdx}
          onCreateRegion={handleCreateRegion}
          onSelectRegion={setActiveRegionIdx}
        />

        <div className="card-subtle stack">
          <div className="row-between">
            <strong style={{ fontSize: "13px" }}>
              Highlighted Word Regions ({regions.length})
            </strong>
            <div className="row">
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  const dur = waveform?.duration_sec ?? selectedTake.duration_sec;
                  const s = Number(Math.max(0, dur * 0.25).toFixed(2));
                  const e = Number(Math.min(dur, s + Math.min(0.6, dur * 0.2)).toFixed(2));
                  handleCreateRegion(s, e);
                }}
              >
                + Add Span Manually
              </button>
              {regions.length > 0 && (
                <button type="button" className="btn btn-sm" onClick={() => setRegions([])}>
                  Clear All
                </button>
              )}
            </div>
          </div>

          {regions.length === 0 ? (
            <p style={{ margin: 0, fontSize: "13px", color: "var(--text-secondary)" }}>
              Click and drag on the waveform above to highlight the exact word(s) you want to re-pronounce or replace.
              Tip: include ~50ms of padding on each side of the word for seamless cross-fading.
            </p>
          ) : (
            <div className="stack" style={{ gap: "8px" }}>
              {regions.map((reg, idx) => (
                <div
                  key={`${idx}-${reg.start_sec}`}
                  className="row-between card"
                  style={{
                    padding: "10px 12px",
                    borderColor: idx === activeRegionIdx ? "var(--region-border)" : "var(--border-subtle)",
                  }}
                  onClick={() => setActiveRegionIdx(idx)}
                >
                  <div className="row">
                    <span className="tag tag-region">Span #{idx + 1}</span>
                    <label htmlFor={`reg-start-${idx}`} className="row" style={{ fontSize: "12px" }}>
                      Start (s)
                      <input
                        id={`reg-start-${idx}`}
                        name={`regionStart_${idx}`}
                        type="number"
                        step="0.01"
                        min={0}
                        max={selectedTake.duration_sec}
                        className="input mono"
                        style={{ width: "86px", padding: "4px 6px" }}
                        value={reg.start_sec}
                        onChange={(e) => updateRegion(idx, { start_sec: Number(e.target.value) })}
                      />
                    </label>
                    <label htmlFor={`reg-end-${idx}`} className="row" style={{ fontSize: "12px" }}>
                      End (s)
                      <input
                        id={`reg-end-${idx}`}
                        name={`regionEnd_${idx}`}
                        type="number"
                        step="0.01"
                        min={0}
                        max={selectedTake.duration_sec}
                        className="input mono"
                        style={{ width: "86px", padding: "4px 6px" }}
                        value={reg.end_sec}
                        onChange={(e) => updateRegion(idx, { end_sec: Number(e.target.value) })}
                      />
                    </label>
                    <label
                      htmlFor={`reg-len-${idx}`}
                      className="row"
                      style={{ fontSize: "12px" }}
                      title="Leave blank to keep original word duration"
                    >
                      New Len (s, opt)
                      <input
                        id={`reg-len-${idx}`}
                        name={`regionFixDuration_${idx}`}
                        type="number"
                        step="0.05"
                        min={0.05}
                        max={10}
                        placeholder={(reg.end_sec - reg.start_sec).toFixed(2)}
                        className="input mono"
                        style={{ width: "86px", padding: "4px 6px" }}
                        value={reg.fix_duration_sec ?? ""}
                        onChange={(e) =>
                          updateRegion(idx, {
                            fix_duration_sec: e.target.value === "" ? null : Number(e.target.value),
                          })
                        }
                      />
                    </label>
                  </div>
                  <button type="button" className="btn btn-sm btn-danger" onClick={() => removeRegion(idx)}>
                    Remove
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="field">
          <label htmlFor="ft-target-text">
            Target Full Transcript (keep surrounding words identical; tweak spelling, punctuation, or wording inside the
            highlighted span)
          </label>
          <textarea
            id="ft-target-text"
            className="textarea"
            value={targetText}
            onChange={(e) => setTargetText(e.target.value)}
            required
          />
        </div>

        <div className="row-between">
          <div className="row">
            <div className="field">
              <label>Quality / Compute Preset</label>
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

            <div className="field" style={{ width: "110px" }}>
              <label htmlFor="ft-seed">Seed (optional)</label>
              <input
                id="ft-seed"
                className="input mono"
                placeholder="Random"
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value)}
              />
            </div>

            <div className="field" style={{ width: "110px" }}>
              <label htmlFor="ft-cfg">CFG Strength</label>
              <input
                id="ft-cfg"
                type="number"
                step="0.1"
                min={0.5}
                max={5}
                className="input mono"
                value={cfgStrength}
                onChange={(e) => setCfgStrength(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="row">
            {selectedTake.chunk_id && (
              <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={promoteToChunk}
                  onChange={(e) => setPromoteToChunk(e.target.checked)}
                />
                Promote to Script Line
              </label>
            )}
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || isBusy || regions.length === 0}
            >
              {submitting ? "Queueing..." : "Fine-Tune Highlighted Words"}
            </button>
          </div>
        </div>
      </form>

      {relatedRevisions.length > 1 && (
        <section className="card stack">
          <h2 style={{ margin: 0, fontSize: "16px" }}>Revisions & A/B Compare ({relatedRevisions.length})</h2>
          <div className="stack" style={{ gap: "10px" }}>
            {relatedRevisions.map((rev) => {
              const isCurrent = rev.id === selectedTake.id;
              return (
                <div
                  key={rev.id}
                  className="card-subtle row-between"
                  style={{
                    borderColor: isCurrent ? "var(--accent)" : "var(--border-subtle)",
                  }}
                >
                  <div className="stack" style={{ gap: "4px", flex: 1 }}>
                    <div className="row">
                      <strong style={{ fontSize: "13px" }}>{rev.label || rev.id}</strong>
                      {isCurrent && <span className="tag tag-primary">Inspecting</span>}
                      {rev.edit_regions.length > 0 && (
                        <span className="tag tag-region">
                          Edited {rev.edit_regions.map((r) => `${r.start_sec.toFixed(2)}-${r.end_sec.toFixed(2)}s`).join(", ")}
                        </span>
                      )}
                      <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                        {formatSec(rev.duration_sec)} · Seed {rev.seed}
                      </span>
                    </div>
                    <div style={{ fontSize: "13px", color: "var(--text-secondary)" }}>{rev.text}</div>
                  </div>
                  <div className="row">
                    <audio controls src={api.takeAudioUrl(rev.id)} style={{ height: "32px", maxWidth: "240px" }} />
                    {!isCurrent && (
                      <button type="button" className="btn btn-sm" onClick={() => onSelectTake(rev.id)}>
                        Open in Editor
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
