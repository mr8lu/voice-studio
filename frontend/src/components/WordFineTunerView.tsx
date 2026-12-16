import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type {
  AudioTake,
  EditRegion,
  StudioJob,
  SystemLimits,
  VoiceProfile,
  WaveformData,
  WordSegment,
} from "../types";
import { WaveformEditor, formatSec } from "./WaveformEditor";

interface WordFineTunerViewProps {
  takes: AudioTake[];
  voices: VoiceProfile[];
  limits: SystemLimits;
  speechAvailable: boolean;
  selectedTakeId: string | null;
  onSelectTake: (takeId: string) => void;
  onJobCreated: (job: StudioJob) => void;
  onError: (msg: string) => void;
  isBusy: boolean;
}

function mergeOverlappingRegions(regions: EditRegion[]): EditRegion[] {
  if (regions.length <= 1) return regions;
  const sorted = [...regions].sort((a, b) => a.start_sec - b.start_sec);
  const merged: EditRegion[] = [{ ...sorted[0] }];
  for (let i = 1; i < sorted.length; i += 1) {
    const prev = merged[merged.length - 1];
    const cur = sorted[i];
    if (cur.start_sec <= prev.end_sec + 0.08) {
      prev.end_sec = Number(Math.max(prev.end_sec, cur.end_sec).toFixed(3));
      prev.fix_duration_sec = null;
    } else {
      merged.push({ ...cur });
    }
  }
  return merged;
}

export function WordFineTunerView({
  takes,
  voices,
  limits,
  speechAvailable,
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
  const [wordSegments, setWordSegments] = useState<WordSegment[]>([]);
  const [detectingWords, setDetectingWords] = useState(false);
  const [regions, setRegions] = useState<EditRegion[]>([]);
  const [activeRegionIdx, setActiveRegionIdx] = useState(0);
  const [targetText, setTargetText] = useState("");
  const [nfeStep, setNfeStep] = useState(24);
  const [cfgStrength, setCfgStrength] = useState(2.0);
  const [seedInput, setSeedInput] = useState("");
  const [promoteToChunk, setPromoteToChunk] = useState(true);
  const [submitting, setSubmitting] = useState(false);

  const durationSec = waveform?.duration_sec ?? selectedTake?.duration_sec ?? 0;
  const exceedsHardwareEditCap = durationSec > limits.max_safe_edit_sec;

  useEffect(() => {
    if (!selectedTake) {
      setWaveform(null);
      setWordSegments([]);
      setRegions([]);
      setTargetText("");
      return;
    }
    setTargetText(selectedTake.text);
    setRegions([]);
    setWordSegments([]);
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

    if (speechAvailable && selectedTake.duration_sec <= limits.max_safe_edit_sec) {
      setDetectingWords(true);
      void api
        .transcribeTake(selectedTake.id)
        .then((res) => {
          if (active) setWordSegments(res.transcription.segments ?? []);
        })
        .catch(() => {})
        .finally(() => {
          if (active) setDetectingWords(false);
        });
    }

    return () => {
      active = false;
    };
  }, [selectedTake?.id, speechAvailable, limits.max_safe_edit_sec]);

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
      const next = mergeOverlappingRegions([
        ...prev,
        { start_sec: Number(startSec.toFixed(3)), end_sec: Number(endSec.toFixed(3)), fix_duration_sec: null },
      ]);
      const idx = next.findIndex((r) => startSec >= r.start_sec - 0.05 && endSec <= r.end_sec + 0.05);
      setActiveRegionIdx(Math.max(0, idx));
      return next;
    });
  };

  const isWordSelected = (seg: WordSegment) => {
    const mid = (seg.start_sec + seg.end_sec) / 2;
    return regions.some((r) => mid >= r.start_sec && mid <= r.end_sec);
  };

  const handleToggleWordChip = (seg: WordSegment) => {
    const pad = 0.045;
    const wStart = Number(Math.max(0, seg.start_sec - pad).toFixed(3));
    const wEnd = Number(Math.min(durationSec || seg.end_sec + pad, Math.max(wStart + 0.12, seg.end_sec + pad)).toFixed(3));
    const mid = (seg.start_sec + seg.end_sec) / 2;

    if (regions.some((r) => mid >= r.start_sec && mid <= r.end_sec)) {
      setRegions((prev) => prev.filter((r) => !(mid >= r.start_sec && mid <= r.end_sec)));
      setActiveRegionIdx(0);
    } else {
      handleCreateRegion(wStart, wEnd);
    }
  };

  const handleDetectWordsManual = async () => {
    if (!selectedTake) return;
    setDetectingWords(true);
    try {
      const res = await api.transcribeTake(selectedTake.id);
      setWordSegments(res.transcription.segments ?? []);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Word timestamp detection failed.");
    } finally {
      setDetectingWords(false);
    }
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
      onError("Select at least one word or drag across the waveform to highlight a phrase.");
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
      onError(err instanceof Error ? err.message : "Failed to queue word fine-tuning.");
    } finally {
      setSubmitting(false);
    }
  };

  if (!selectedTake) {
    return (
      <div className="stack">
        <div className="page-header">
          <div>
            <span className="eyebrow">Optional Precision Polish</span>
            <h1 className="page-title">Enhance Words & Phrases</h1>
            <p className="page-subtitle">
              Generate a clip in Quick Generate or Script Studio first, then return here to surgically re-pronounce or
              replace individual words without altering the surrounding performance.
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
          <span className="eyebrow">Optional Precision Polish</span>
          <h1 className="page-title">Enhance Words & Phrases</h1>
          <p className="page-subtitle">
            Tap any detected word or drag across the waveform to isolate a word or phrase, adjust the wording if
            needed, and queue an in-place neural infill.
          </p>
        </div>

        <div className="field" style={{ minWidth: "280px" }}>
          <label htmlFor="ft-take-select">Source Take</label>
          <select
            id="ft-take-select"
            className="select"
            value={selectedTake.id}
            onChange={(e) => onSelectTake(e.target.value)}
          >
            {takes.map((t) => (
              <option key={t.id} value={t.id}>
                {t.label || t.id} ({formatSec(t.duration_sec)}) - {t.text.slice(0, 38)}
                {t.text.length > 38 ? "..." : ""}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="step-flow" aria-label="Word Enhancement Workflow">
        <span className={`step-pill${regions.length === 0 ? " active" : ""}`}>
          <span className="step-num">1</span> Select Word or Phrase
        </span>
        <span>-&gt;</span>
        <span className={`step-pill${regions.length > 0 ? " active" : ""}`}>
          <span className="step-num">2</span> Verify Transcript & Defaults
        </span>
        <span>-&gt;</span>
        <span className="step-pill">
          <span className="step-num">3</span> Queue Fine-Tune
        </span>
      </div>

      {exceedsHardwareEditCap && (
        <div className="banner banner-warning" role="alert">
          <span>
            This take is <strong className="mono">{formatSec(durationSec)}</strong>, exceeding your hardware safe edit
            limit (<strong className="mono">{limits.max_safe_edit_sec}s</strong>). Split long monologues into shorter
            parts in Script Studio for word-level infilling.
          </span>
        </div>
      )}

      <form className="card stack" onSubmit={(e) => void handleSubmitEdit(e)}>
        <div className="row-between">
          <div className="row">
            <strong>{selectedTake.label || selectedTake.id}</strong>
            {voice && <span className="tag tag-primary">{voice.name}</span>}
            <span className="tag mono">{formatSec(durationSec)}</span>
            {selectedTake.source_take_id && <span className="tag tag-region">Word-Enhanced</span>}
          </div>
          <div className="row">
            <a className="btn btn-sm" href={api.takeAudioUrl(selectedTake.id)} download={`${selectedTake.id}.wav`}>
              Download WAV
            </a>
          </div>
        </div>

        {/* Step 1A: Clickable Word Chips powered by Apple SpeechAnalyzer */}
        <div className="card-subtle stack" style={{ gap: "10px" }}>
          <div className="row-between">
            <span style={{ fontSize: "12.5px", fontWeight: 600, color: "var(--text-secondary)" }}>
              1. Tap words to isolate (adjacent words merge into a phrase) or drag on the waveform
            </span>
            <div className="row">
              {speechAvailable && (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={detectingWords}
                  onClick={() => void handleDetectWordsManual()}
                >
                  {detectingWords ? "Detecting..." : wordSegments.length > 0 ? "Refresh Words" : "Detect Words"}
                </button>
              )}
              {regions.length > 0 && (
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => setRegions([])}>
                  Clear Selection ({regions.length})
                </button>
              )}
            </div>
          </div>

          {wordSegments.length > 0 ? (
            <div className="word-chip-cloud" role="group" aria-label="Detected spoken words">
              {wordSegments.map((seg, i) => {
                const selected = isWordSelected(seg);
                return (
                  <button
                    key={`${i}-${seg.start_sec}`}
                    type="button"
                    className={`word-chip${selected ? " selected" : ""}`}
                    onClick={() => handleToggleWordChip(seg)}
                    aria-pressed={selected}
                  >
                    <span>{seg.text}</span>
                    <span className="word-chip-time mono">{seg.start_sec.toFixed(1)}s</span>
                  </button>
                );
              })}
            </div>
          ) : (
            <span className="field-hint">
              {detectingWords
                ? "Analyzing word timestamps with macOS SpeechAnalyzer..."
                : "Drag across the waveform below to highlight the exact word or phrase to regenerate."}
            </span>
          )}
        </div>

        {/* Step 1B: Interactive Waveform */}
        <WaveformEditor
          audioUrl={api.takeAudioUrl(selectedTake.id)}
          peaks={waveform?.peaks ?? []}
          durationSec={durationSec}
          height={128}
          selectable
          regions={regions}
          activeRegionIndex={activeRegionIdx}
          onCreateRegion={handleCreateRegion}
          onSelectRegion={setActiveRegionIdx}
        />

        {regions.length > 0 && (
          <div className="stack" style={{ gap: "8px" }}>
            {regions.map((reg, idx) => (
              <div
                key={`${idx}-${reg.start_sec}`}
                className="row-between card-subtle"
                style={{
                  padding: "10px 14px",
                  borderColor: idx === activeRegionIdx ? "var(--region-border)" : "var(--border-subtle)",
                }}
                onClick={() => setActiveRegionIdx(idx)}
              >
                <div className="row">
                  <span className="tag tag-region mono">Phrase #{idx + 1}</span>
                  <label className="row" style={{ fontSize: "12px" }}>
                    Start
                    <input
                      type="number"
                      step="0.01"
                      min={0}
                      max={reg.end_sec - 0.05}
                      className="input mono"
                      style={{ width: "82px", padding: "4px 8px", fontSize: "12px" }}
                      value={reg.start_sec}
                      onChange={(e) => updateRegion(idx, { start_sec: Number(e.target.value) })}
                    />
                  </label>
                  <label className="row" style={{ fontSize: "12px" }}>
                    End
                    <input
                      type="number"
                      step="0.01"
                      min={reg.start_sec + 0.05}
                      max={durationSec}
                      className="input mono"
                      style={{ width: "82px", padding: "4px 8px", fontSize: "12px" }}
                      value={reg.end_sec}
                      onChange={(e) => updateRegion(idx, { end_sec: Number(e.target.value) })}
                    />
                  </label>
                  <span className="mono" style={{ fontSize: "11.5px", color: "var(--text-muted)" }}>
                    ({formatSec(Math.max(0, reg.end_sec - reg.start_sec))})
                  </span>
                </div>
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => removeRegion(idx)}>
                  Remove
                </button>
              </div>
            ))}
          </div>
        )}

        {/* Step 2: Target Transcript */}
        <div className="field">
          <div className="row-between">
            <label htmlFor="ft-target-text">2. Spoken Transcript (keep as-is to fix pronunciation, or edit words)</label>
            {targetText !== selectedTake.text && (
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={() => setTargetText(selectedTake.text)}
              >
                Reset Text
              </button>
            )}
          </div>
          <textarea
            id="ft-target-text"
            className="textarea"
            value={targetText}
            onChange={(e) => setTargetText(e.target.value)}
            required
          />
        </div>

        {/* Step 2B: Collapsible Sensible Defaults */}
        <details className="disclosure">
          <summary>
            <span>Configuration · Defaults ({nfeStep} steps · CFG {cfgStrength.toFixed(1)})</span>
            <span className="mono" style={{ fontSize: "11.5px" }}>Adjust</span>
          </summary>
          <div className="disclosure-body">
            <div className="row" style={{ gap: "18px" }}>
              <div className="field">
                <label>Synthesis Quality</label>
                <div className="segmented">
                  {[
                    { label: "Fast (16)", steps: 16 },
                    { label: "Balanced (24)", steps: 24 },
                    { label: "Studio (32)", steps: 32 },
                  ].map((p) => (
                    <button
                      key={p.steps}
                      type="button"
                      className={nfeStep === p.steps ? "active" : ""}
                      onClick={() => setNfeStep(p.steps)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field" style={{ width: "100px" }}>
                <label htmlFor="ft-cfg">Guidance</label>
                <input
                  id="ft-cfg"
                  type="number"
                  step="0.1"
                  min={0.5}
                  max={5.0}
                  className="input mono"
                  value={cfgStrength}
                  onChange={(e) => setCfgStrength(Number(e.target.value))}
                />
              </div>

              <div className="field" style={{ width: "110px" }}>
                <label htmlFor="ft-seed">Seed</label>
                <input
                  id="ft-seed"
                  className="input mono"
                  placeholder="Random"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                />
              </div>
            </div>

            {selectedTake.project_id && selectedTake.chunk_id && (
              <label className="row" style={{ fontSize: "13px", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={promoteToChunk}
                  onChange={(e) => setPromoteToChunk(e.target.checked)}
                />
                Automatically set enhanced take as active in Script Studio
              </label>
            )}
          </div>
        </details>

        {/* Step 3: Queue Action */}
        <div className="row-between">
          <span className="field-hint">
            Unselected audio remains bit-identical; only highlighted spans are re-synthesized.
          </span>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={submitting || isBusy || regions.length === 0 || exceedsHardwareEditCap}
          >
            {submitting ? "Queueing..." : "Queue Word Fine-Tune"}
          </button>
        </div>
      </form>

      {relatedRevisions.length > 1 && (
        <section className="card stack">
          <div className="row-between">
            <h2 style={{ margin: 0, fontSize: "15px", fontWeight: 650 }}>
              Revision History ({relatedRevisions.length})
            </h2>
            <span className="field-hint">Compare original and word-enhanced takes</span>
          </div>
          <div className="stack" style={{ gap: "10px" }}>
            {relatedRevisions.map((rev) => {
              const isCurrent = rev.id === selectedTake.id;
              return (
                <div
                  key={rev.id}
                  className="card-subtle stack"
                  style={{
                    gap: "8px",
                    borderColor: isCurrent ? "var(--accent)" : "var(--border-subtle)",
                  }}
                >
                  <div className="row-between">
                    <div className="row">
                      <strong style={{ fontSize: "13px" }}>{rev.label || rev.id}</strong>
                      {rev.source_take_id ? (
                        <span className="tag tag-region">Enhanced ({rev.edit_regions.length})</span>
                      ) : (
                        <span className="tag">Original</span>
                      )}
                      <span className="tag mono">{formatSec(rev.duration_sec)}</span>
                    </div>
                    {!isCurrent && (
                      <button type="button" className="btn btn-sm" onClick={() => onSelectTake(rev.id)}>
                        Load in Editor
                      </button>
                    )}
                  </div>
                  <audio controls src={api.takeAudioUrl(rev.id)} style={{ width: "100%", height: "34px" }} />
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
