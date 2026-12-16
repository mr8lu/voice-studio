import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { AudioTake, ScriptChunk, ScriptProject, StudioJob, VoiceProfile } from "../types";
import { formatSec } from "./WaveformEditor";

interface ScriptStudioViewProps {
  projects: ScriptProject[];
  voices: VoiceProfile[];
  takes: AudioTake[];
  onRefresh: () => Promise<void>;
  onJobCreated: (job: StudioJob) => void;
  onOpenFineTuner: (takeId: string) => void;
  onError: (msg: string) => void;
  isBusy: boolean;
}

export function ScriptStudioView({
  projects,
  voices,
  takes,
  onRefresh,
  onJobCreated,
  onOpenFineTuner,
  onError,
  isBusy,
}: ScriptStudioViewProps) {
  const [selectedProjectId, setSelectedProjectId] = useState<string>(projects[0]?.id ?? "");
  const [showNewProject, setShowNewProject] = useState(false);
  const [newProjName, setNewProjName] = useState("");
  const [newProjScript, setNewProjScript] = useState("");
  const [newProjVoiceId, setNewProjVoiceId] = useState(voices[0]?.id ?? "");
  const [quickImportFile, setQuickImportFile] = useState<File | null>(null);
  const [quickImportRefText, setQuickImportRefText] = useState("");
  const [quickImportDragOver, setQuickImportDragOver] = useState(false);
  const [quickImporting, setQuickImporting] = useState(false);
  const quickImportRef = useRef<HTMLInputElement | null>(null);

  const [newLineText, setNewLineText] = useState("");
  const [stitching, setStitching] = useState(false);
  const [stitchBust, setStitchBust] = useState("");
  const [stitchNotice, setStitchNotice] = useState<string | null>(null);

  const [draftTexts, setDraftTexts] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!selectedProjectId && projects.length > 0) {
      setSelectedProjectId(projects[0].id);
    }
  }, [projects, selectedProjectId]);

  useEffect(() => {
    if (!newProjVoiceId && voices.length > 0) {
      const def = voices.find((v) => v.is_default) ?? voices[0];
      setNewProjVoiceId(def.id);
    }
  }, [voices, newProjVoiceId]);

  const project = useMemo(
    () => projects.find((p) => p.id === selectedProjectId) ?? projects[0] ?? null,
    [projects, selectedProjectId],
  );

  const effectiveVoiceId = useMemo(() => {
    if (!project) return "";
    if (voices.some((v) => v.id === project.voice_id)) return project.voice_id;
    return voices.find((v) => v.is_default)?.id ?? voices[0]?.id ?? project.voice_id;
  }, [project, voices]);

  const takesById = useMemo(() => new Map(takes.map((t) => [t.id, t])), [takes]);

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newProjName.trim() || !newProjVoiceId) {
      onError("Provide a project name and voice.");
      return;
    }
    const paragraphs = newProjScript
      .split(/\n+/)
      .map((line) => line.trim())
      .filter(Boolean);
    try {
      const { project: created } = await api.createProject({
        name: newProjName.trim(),
        voice_id: newProjVoiceId,
        pause_seconds: 0.45,
        chunks: paragraphs.map((text) => ({ text })),
      });
      setNewProjName("");
      setNewProjScript("");
      setShowNewProject(false);
      await onRefresh();
      setSelectedProjectId(created.id);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to create script project.");
    }
  };

  const handleGenerateChunk = async (chunk: ScriptChunk, idx: number, freshSeed: boolean) => {
    if (!project) return;
    const text = (draftTexts[chunk.id] ?? chunk.text).trim();
    if (!text) {
      onError("Line text cannot be empty.");
      return;
    }
    try {
      if (text !== chunk.text) {
        await api.updateChunk(project.id, chunk.id, { text });
      }
      if (effectiveVoiceId && effectiveVoiceId !== project.voice_id) {
        await api.updateProject(project.id, { voice_id: effectiveVoiceId });
      }
      const { job } = await api.generate({
        voice_id: effectiveVoiceId || project.voice_id,
        text,
        seed: freshSeed ? null : chunk.seed,
        speed: chunk.speed,
        cfg_strength: chunk.cfg_strength,
        nfe_step: chunk.nfe_step,
        label: `${project.name} - Part ${String(idx + 1).padStart(2, "0")}`,
        project_id: project.id,
        chunk_id: chunk.id,
      });
      onJobCreated(job);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to queue generation.");
    }
  };

  const handleSaveChunkSettings = async (
    chunk: ScriptChunk,
    patch: Partial<Pick<ScriptChunk, "text" | "seed" | "speed" | "nfe_step" | "active_take_id">>,
  ) => {
    if (!project) return;
    try {
      await api.updateChunk(project.id, chunk.id, patch);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update script line.");
    }
  };

  const handleAddChunk = async () => {
    if (!project || !newLineText.trim()) return;
    try {
      await api.addChunk(project.id, { text: newLineText.trim(), nfe_step: 24 });
      setNewLineText("");
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to add script line.");
    }
  };

  const handleDeleteChunk = async (chunkId: string) => {
    if (!project) return;
    try {
      await api.deleteChunk(project.id, chunkId);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to delete line.");
    }
  };

  const handleStitch = async () => {
    if (!project) return;
    setStitching(true);
    setStitchNotice(null);
    try {
      const res = await api.stitchProject(project.id, project.pause_seconds);
      setStitchBust(String(Date.now()));
      const missingText =
        res.missing_chunks.length > 0 ? ` (missing parts: ${res.missing_chunks.join(", ")})` : " (all parts included)";
      setStitchNotice(
        `Stitched ${res.included_count} parts into ${formatSec(res.stitched_duration_sec)} master WAV${missingText}.`,
      );
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to stitch project audio.");
    } finally {
      setStitching(false);
    }
  };

  const handleQuickImportVoice = async () => {
    if (!quickImportFile) {
      onError("Drop an audio file first.");
      return;
    }
    setQuickImporting(true);
    try {
      const form = new FormData();
      const label = quickImportFile.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ") || "Imported Voice";
      form.append("name", label);
      form.append("ref_text", quickImportRefText.trim());
      form.append("auto_crop", "true");
      form.append("description", "Imported from iOS .m4a / audio in Script Studio");
      form.append("tags", "Imported");
      form.append("is_default", "false");
      form.append("audio", quickImportFile);
      const { voice } = await api.createVoice(form);
      setQuickImportFile(null);
      setQuickImportRefText("");
      await onRefresh();
      setNewProjVoiceId(voice.id);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to import voice audio.");
    } finally {
      setQuickImporting(false);
    }
  };

  const readyCount = project ? project.chunks.filter((c) => Boolean(c.active_take_id)).length : 0;

  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Script Studio</h1>
          <p className="page-subtitle">
            Generate, audition, word-tune, and stitch multi-part monologues or narration scripts line by line without
            re-rendering the entire recording.
          </p>
        </div>

        <div className="row">
          {projects.length > 0 && (
            <select
              aria-label="Select script project"
              className="select"
              style={{ width: "220px" }}
              value={project?.id ?? ""}
              onChange={(e) => {
                setSelectedProjectId(e.target.value);
                setStitchNotice(null);
              }}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({p.chunks.length} parts)
                </option>
              ))}
            </select>
          )}
          <button type="button" className="btn btn-primary" onClick={() => setShowNewProject((s) => !s)}>
            {showNewProject ? "Close" : "+ New Script"}
          </button>
        </div>
      </div>

      {showNewProject && (
        <form className="card stack" onSubmit={(e) => void handleCreateProject(e)}>
          <h2 style={{ margin: 0, fontSize: "17px" }}>Create Script Project</h2>
          <div className="grid-2">
            <div className="field">
              <label htmlFor="new-proj-name">Project Name</label>
              <input
                id="new-proj-name"
                className="input"
                placeholder="e.g. Monologue #2 - Opening"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="new-proj-voice">Voice Clone</label>
              <select
                id="new-proj-voice"
                className="select"
                value={newProjVoiceId}
                onChange={(e) => setNewProjVoiceId(e.target.value)}
              >
                {voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name}
                    {v.lora_adapter?.enabled ? " (LoRA Active)" : ""}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="card-subtle stack">
            <div className="row-between">
              <strong style={{ fontSize: "13px" }}>Or drop an iOS Voice Memo (.m4a) to create a Voice Clone</strong>
              {quickImportFile && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setQuickImportFile(null);
                    setQuickImportRefText("");
                  }}
                >
                  Clear File
                </button>
              )}
            </div>
            <div
              className={`dropzone${quickImportDragOver ? " drag-over" : ""}`}
              style={{ padding: "12px 14px" }}
              onDragOver={(e) => {
                e.preventDefault();
                setQuickImportDragOver(true);
              }}
              onDragLeave={() => setQuickImportDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setQuickImportDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) setQuickImportFile(f);
              }}
              onClick={() => quickImportRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  quickImportRef.current?.click();
                }
              }}
            >
              <input
                ref={quickImportRef}
                type="file"
                accept=".m4a,.caf,.aac,.wav,.mp3,.flac,.ogg,.aif,.aiff,.webm,audio/*"
                style={{ display: "none" }}
                onChange={(e) => setQuickImportFile(e.target.files?.[0] ?? null)}
              />
              <div className="dropzone-title" style={{ fontSize: "13px" }}>
                {quickImportFile
                  ? `Selected: ${quickImportFile.name}`
                  : "Drop iOS .m4a / audio clip here to auto-convert to 24 kHz WAV"}
              </div>
            </div>
            {quickImportFile && (
              <div className="row">
                <input
                  className="input"
                  placeholder="Optional transcript (leave blank to auto-detect & smart-crop via Apple Speech)..."
                  value={quickImportRefText}
                  onChange={(e) => setQuickImportRefText(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={quickImporting}
                  onClick={() => void handleQuickImportVoice()}
                >
                  {quickImporting ? "Preparing..." : "Import & Select Voice"}
                </button>
              </div>
            )}
          </div>

          <div className="field">
            <label htmlFor="new-proj-script">Script Lines (one paragraph per line = one audio part)</label>
            <textarea
              id="new-proj-script"
              className="textarea"
              style={{ minHeight: "120px" }}
              placeholder={"First sentence or beat...\nSecond sentence or beat..."}
              value={newProjScript}
              onChange={(e) => setNewProjScript(e.target.value)}
            />
          </div>
          <div className="row">
            <button type="submit" className="btn btn-primary">
              Create Project
            </button>
            <button type="button" className="btn" onClick={() => setShowNewProject(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {project && (
        <>
          <section className="card stack">
            <div className="row-between">
              <div className="row">
                <h2 style={{ margin: 0, fontSize: "18px" }}>{project.name}</h2>
                <span className="tag tag-success">
                  {readyCount} / {project.chunks.length} parts ready
                </span>
              </div>

              <div className="row">
                <label htmlFor="proj-voice-select" className="row" style={{ fontSize: "12px" }}>
                  Voice
                  <select
                    id="proj-voice-select"
                    name="projectVoice"
                    className="select"
                    style={{ width: "180px", padding: "5px 8px", fontSize: "13px" }}
                    value={effectiveVoiceId}
                    onChange={(e) =>
                      void api
                        .updateProject(project.id, { voice_id: e.target.value })
                        .then(() => onRefresh())
                        .catch((err) => onError(err instanceof Error ? err.message : "Failed to switch voice."))
                    }
                  >
                    {voices.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label htmlFor="proj-pause-sec" className="row" style={{ fontSize: "12px" }}>
                  Pause (s)
                  <input
                    id="proj-pause-sec"
                    name="projectPauseSeconds"
                    type="number"
                    step="0.05"
                    min={0}
                    max={3}
                    className="input mono"
                    style={{ width: "76px", padding: "5px 8px", fontSize: "13px" }}
                    value={project.pause_seconds}
                    onChange={(e) =>
                      void api
                        .updateProject(project.id, { pause_seconds: Number(e.target.value) })
                        .then(() => onRefresh())
                        .catch(() => {})
                    }
                  />
                </label>

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={stitching || readyCount === 0}
                  onClick={() => void handleStitch()}
                >
                  {stitching ? "Stitching..." : "Stitch Master WAV"}
                </button>
              </div>
            </div>

            {stitchNotice && (
              <div className="banner banner-info">
                <span>{stitchNotice}</span>
              </div>
            )}

            {project.stitched_filename && (
              <div className="card-subtle row-between">
                <div className="row">
                  <strong style={{ fontSize: "13px" }}>Master Stitched Track</strong>
                  {project.stitched_duration_sec && (
                    <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                      {formatSec(project.stitched_duration_sec)}
                    </span>
                  )}
                </div>
                <div className="row" style={{ flex: 1, justifyContent: "flex-end" }}>
                  <audio
                    controls
                    src={api.stitchedAudioUrl(project.id, stitchBust || project.updated_at)}
                    style={{ height: "34px", minWidth: "280px" }}
                  />
                  <a
                    className="btn btn-sm"
                    href={api.stitchedAudioUrl(project.id, stitchBust || project.updated_at)}
                    download={`${project.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_full.wav`}
                  >
                    Download Master
                  </a>
                </div>
              </div>
            )}
          </section>

          <div className="stack">
            {project.chunks.map((chunk, idx) => {
              const activeTake = chunk.active_take_id ? takesById.get(chunk.active_take_id) ?? null : null;
              const chunkTakes = chunk.take_ids
                .map((tid) => takesById.get(tid))
                .filter((t): t is AudioTake => Boolean(t));
              const draftText = draftTexts[chunk.id] ?? chunk.text;
              const isDirty = draftText !== chunk.text;

              return (
                <article key={chunk.id} className="card stack">
                  <div className="row-between">
                    <div className="row">
                      <span className="tag tag-primary mono">Part {String(idx + 1).padStart(2, "0")}</span>
                      {activeTake ? (
                        <span className="tag tag-success mono">{formatSec(activeTake.duration_sec)}</span>
                      ) : (
                        <span className="tag">Not Generated Yet</span>
                      )}
                      {activeTake?.source_take_id && <span className="tag tag-region">Word-Tuned</span>}
                    </div>

                    <div className="row">
                      <label htmlFor={`chunk-speed-${chunk.id}`} className="row" style={{ fontSize: "12px" }}>
                        Speed
                        <input
                          id={`chunk-speed-${chunk.id}`}
                          name={`chunkSpeed_${chunk.id}`}
                          type="number"
                          step="0.05"
                          min={0.5}
                          max={2.0}
                          className="input mono"
                          style={{ width: "68px", padding: "4px 6px", fontSize: "12px" }}
                          value={chunk.speed}
                          onChange={(e) => void handleSaveChunkSettings(chunk, { speed: Number(e.target.value) })}
                        />
                      </label>

                      <label htmlFor={`chunk-steps-${chunk.id}`} className="row" style={{ fontSize: "12px" }}>
                        Steps
                        <select
                          id={`chunk-steps-${chunk.id}`}
                          name={`chunkSteps_${chunk.id}`}
                          className="select mono"
                          style={{ width: "70px", padding: "4px 6px", fontSize: "12px" }}
                          value={chunk.nfe_step}
                          onChange={(e) => void handleSaveChunkSettings(chunk, { nfe_step: Number(e.target.value) })}
                        >
                          <option value={16}>16</option>
                          <option value={24}>24</option>
                          <option value={32}>32</option>
                        </select>
                      </label>

                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() => void handleDeleteChunk(chunk.id)}
                      >
                        Remove
                      </button>
                    </div>
                  </div>

                  <textarea
                    id={`chunk-text-${chunk.id}`}
                    name={`chunkText_${chunk.id}`}
                    aria-label={`Script text for Part ${idx + 1}`}
                    className="textarea"
                    style={{ minHeight: "64px" }}
                    value={draftText}
                    onChange={(e) => setDraftTexts((prev) => ({ ...prev, [chunk.id]: e.target.value }))}
                  />

                  <div className="row-between">
                    <div className="row">
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        disabled={isBusy}
                        onClick={() => void handleGenerateChunk(chunk, idx, false)}
                      >
                        {activeTake ? "Regenerate" : "Generate Part"}
                      </button>
                      {activeTake && (
                        <>
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={isBusy}
                            onClick={() => void handleGenerateChunk(chunk, idx, true)}
                          >
                            New Variation
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm btn-accent-soft"
                            onClick={() => onOpenFineTuner(activeTake.id)}
                          >
                            Enhance Words
                          </button>
                        </>
                      )}
                      {isDirty && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => void handleSaveChunkSettings(chunk, { text: draftText.trim() })}
                        >
                          Save Text
                        </button>
                      )}
                    </div>

                    {chunkTakes.length > 1 && (
                      <select
                        aria-label={`Select take version for Part ${idx + 1}`}
                        className="select"
                        style={{ width: "220px", padding: "4px 8px", fontSize: "12px" }}
                        value={chunk.active_take_id ?? ""}
                        onChange={(e) => void handleSaveChunkSettings(chunk, { active_take_id: e.target.value })}
                      >
                        {chunkTakes.map((t, tIdx) => (
                          <option key={t.id} value={t.id}>
                            Take #{tIdx + 1} ({formatSec(t.duration_sec)}) {t.source_take_id ? "[Tuned]" : ""}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>

                  {activeTake && (
                    <div className="row-between card-subtle" style={{ padding: "8px 12px" }}>
                      <audio
                        controls
                        src={api.takeAudioUrl(activeTake.id)}
                        style={{ width: "100%", maxWidth: "480px", height: "34px" }}
                      />
                      <a
                        className="btn btn-sm"
                        href={api.takeAudioUrl(activeTake.id)}
                        download={`part_${String(idx + 1).padStart(2, "0")}.wav`}
                      >
                        Download WAV
                      </a>
                    </div>
                  )}
                </article>
              );
            })}
          </div>

          <div className="card stack">
            <div className="field">
              <label htmlFor="add-chunk-text">Add Next Script Part</label>
              <textarea
                id="add-chunk-text"
                className="textarea"
                placeholder="Write a new monologue beat or paragraph..."
                value={newLineText}
                onChange={(e) => setNewLineText(e.target.value)}
              />
            </div>
            <div className="row">
              <button
                type="button"
                className="btn btn-primary"
                disabled={!newLineText.trim()}
                onClick={() => void handleAddChunk()}
              >
                + Add Line to Script
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
