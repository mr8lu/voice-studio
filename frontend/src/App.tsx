import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import { QuickGenerateView } from "./components/QuickGenerateView";
import { ScriptStudioView } from "./components/ScriptStudioView";
import { VoiceLibraryView } from "./components/VoiceLibraryView";
import { WordFineTunerView } from "./components/WordFineTunerView";
import type {
  ActiveTab,
  AudioTake,
  EngineStatus,
  RecordingPrompt,
  ScriptProject,
  StudioJob,
  VoiceProfile,
} from "./types";

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("voice-studio-theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [activeTab, setActiveTab] = useState<ActiveTab>("library");

  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [takes, setTakes] = useState<AudioTake[]>([]);
  const [projects, setProjects] = useState<ScriptProject[]>([]);
  const [prompts, setPrompts] = useState<RecordingPrompt[]>([]);
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [jobs, setJobs] = useState<StudioJob[]>([]);

  const [selectedTakeId, setSelectedTakeId] = useState<string | null>(null);
  const [quickVoiceId, setQuickVoiceId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const completedJobsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("voice-studio-theme", theme);
  }, [theme]);

  const refreshAll = useCallback(async () => {
    try {
      const [healthRes, voicesRes, takesRes, projectsRes, jobsRes] = await Promise.all([
        api.health(),
        api.listVoices(),
        api.listTakes(),
        api.listProjects(),
        api.listJobs(),
      ]);
      setEngine(healthRes.engine);
      setVoices(voicesRes.voices);
      setTakes(takesRes.takes);
      setProjects(projectsRes.projects);
      setJobs(jobsRes.jobs);
      setSelectedTakeId((prev) => prev ?? takesRes.takes[0]?.id ?? null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to connect to local Voice Studio backend.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
    void api
      .prompts()
      .then((res) => setPrompts(res.prompts))
      .catch(() => {});
  }, [refreshAll]);

  const activeJobs = useMemo(
    () => jobs.filter((j) => j.status === "queued" || j.status === "running"),
    [jobs],
  );

  // Poll /api/jobs ONLY while at least one job is queued/running (0% idle CPU!)
  useEffect(() => {
    if (activeJobs.length === 0) return;
    const timer = window.setInterval(() => {
      void api
        .listJobs()
        .then(async (res) => {
          setJobs(res.jobs);
          setEngine(res.engine);
          let needsRefresh = false;
          let newestFineTunedId: string | null = null;

          for (const job of res.jobs) {
            if (
              (job.status === "completed" || job.status === "failed") &&
              !completedJobsRef.current.has(job.id)
            ) {
              completedJobsRef.current.add(job.id);
              needsRefresh = true;
              if (job.status === "failed" && job.error) {
                setErrorMsg(job.error);
              } else if (job.kind === "word_edit" && job.result?.take?.id) {
                newestFineTunedId = job.result.take.id;
              }
            }
          }
          if (needsRefresh) {
            await refreshAll();
            if (newestFineTunedId) {
              setSelectedTakeId(newestFineTunedId);
            }
          }
        })
        .catch(() => {});
    }, 900);
    return () => window.clearInterval(timer);
  }, [activeJobs.length, refreshAll]);

  const handleJobCreated = (job: StudioJob) => {
    setErrorMsg(null);
    setJobs((prev) => [job, ...prev]);
  };

  const handleUnloadEngine = async () => {
    try {
      const res = await api.unloadEngine();
      setEngine(res.engine);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to release engine memory.");
    }
  };

  const handleOpenFineTuner = (takeId: string) => {
    setSelectedTakeId(takeId);
    setActiveTab("finetune");
  };

  const handleUseVoiceInQuick = (voiceId: string) => {
    setQuickVoiceId(voiceId);
    setActiveTab("quick");
  };

  const handleDeleteTake = async (takeId: string) => {
    try {
      await api.deleteTake(takeId);
      await refreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to delete take.");
    }
  };

  const isBusy = activeJobs.length > 0;

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Primary Navigation">
        <div className="brand">
          <h1 className="brand-title">
            <span className="brand-dot" aria-hidden="true" />
            Voice Studio
          </h1>
          <p className="brand-subtitle">Local F5-TTS Library & Word Fine-Tuner</p>
        </div>

        <nav className="nav-list">
          <button
            type="button"
            className={`nav-btn${activeTab === "library" ? " active" : ""}`}
            onClick={() => setActiveTab("library")}
          >
            <span>Voice Library</span>
            <span className="nav-badge tabular">{voices.length}</span>
          </button>

          <button
            type="button"
            className={`nav-btn${activeTab === "finetune" ? " active" : ""}`}
            onClick={() => setActiveTab("finetune")}
          >
            <span>Word Fine-Tuner</span>
            <span className="nav-badge tabular">{takes.length}</span>
          </button>

          <button
            type="button"
            className={`nav-btn${activeTab === "scripts" ? " active" : ""}`}
            onClick={() => setActiveTab("scripts")}
          >
            <span>Script Studio</span>
            <span className="nav-badge tabular">{projects.length}</span>
          </button>

          <button
            type="button"
            className={`nav-btn${activeTab === "quick" ? " active" : ""}`}
            onClick={() => setActiveTab("quick")}
          >
            <span>Quick Generate</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="engine-card" aria-live="polite">
            <div className="engine-header">
              <strong>F5-TTS Engine</strong>
              <span
                className={`status-pill${engine?.busy ? " busy" : engine?.loaded ? " loaded" : ""}`}
              >
                <span className="status-dot" aria-hidden="true" />
                {engine?.busy ? "Working" : engine?.loaded ? "Loaded" : "Standby"}
              </span>
            </div>

            <div style={{ color: "var(--text-secondary)", lineHeight: 1.4 }}>
              {engine?.loaded ? (
                <>
                  Device: <strong className="mono">{engine.device}</strong>
                  {engine.active_lora && (
                    <>
                      <br />
                      LoRA: <strong className="mono">active</strong>
                    </>
                  )}
                  <br />
                  Auto-unloads after {Math.round(engine.idle_timeout_seconds / 60)}m idle.
                </>
              ) : (
                "Weights unloaded (0 MB model RAM). Loads on demand."
              )}
            </div>

            {engine?.loaded && (
              <button
                type="button"
                className="btn btn-sm"
                disabled={engine.busy}
                onClick={() => void handleUnloadEngine()}
              >
                Free Model Memory
              </button>
            )}
          </div>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? "Switch to Dark Theme" : "Switch to Light Theme"}
          </button>
        </div>
      </aside>

      <main className="main-area">
        {errorMsg && (
          <div className="banner banner-error" role="alert">
            <span>{errorMsg}</span>
            <button type="button" className="btn btn-sm" onClick={() => setErrorMsg(null)}>
              Dismiss
            </button>
          </div>
        )}

        {activeJobs.length > 0 && (
          <div className="banner banner-info" role="status" aria-live="polite">
            <div>
              <strong>
                {activeJobs[0].kind === "word_edit"
                  ? "Word Fine-Tuning"
                  : activeJobs[0].kind === "lora_train"
                    ? "Training Voice LoRA"
                    : "Synthesizing Audio"}
                :
              </strong>{" "}
              {activeJobs[0].message}
              {activeJobs.length > 1 ? ` (+${activeJobs.length - 1} queued)` : ""}
            </div>
            <span className="mono">{activeJobs[0].elapsed_sec.toFixed(1)}s</span>
          </div>
        )}

        {loading ? (
          <div className="card">Loading local Voice Studio workspace...</div>
        ) : (
          <>
            {activeTab === "library" && (
              <VoiceLibraryView
                voices={voices}
                prompts={prompts}
                activeJobs={activeJobs}
                isBusy={isBusy}
                onRefresh={refreshAll}
                onJobCreated={handleJobCreated}
                onUseVoiceInQuick={handleUseVoiceInQuick}
                onError={setErrorMsg}
              />
            )}

            {activeTab === "finetune" && (
              <WordFineTunerView
                takes={takes}
                voices={voices}
                selectedTakeId={selectedTakeId}
                onSelectTake={setSelectedTakeId}
                onJobCreated={handleJobCreated}
                onError={setErrorMsg}
                isBusy={isBusy}
              />
            )}

            {activeTab === "scripts" && (
              <ScriptStudioView
                projects={projects}
                voices={voices}
                takes={takes}
                onRefresh={refreshAll}
                onJobCreated={handleJobCreated}
                onOpenFineTuner={handleOpenFineTuner}
                onError={setErrorMsg}
                isBusy={isBusy}
              />
            )}

            {activeTab === "quick" && (
              <QuickGenerateView
                voices={voices}
                takes={takes}
                initialVoiceId={quickVoiceId}
                onJobCreated={handleJobCreated}
                onOpenFineTuner={handleOpenFineTuner}
                onDeleteTake={handleDeleteTake}
                onError={setErrorMsg}
                isBusy={isBusy}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
