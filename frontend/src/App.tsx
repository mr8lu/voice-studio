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
  HardwareProfile,
  RecordingPrompt,
  ScriptProject,
  SpeechStatus,
  StudioJob,
  SystemLimits,
  VoiceProfile,
} from "./types";

const FALLBACK_LIMITS: SystemLimits = {
  max_safe_ref_sec: 18,
  ideal_min_ref_sec: 6,
  ideal_max_ref_sec: 12,
  max_safe_edit_sec: 38,
  max_snippet_sec: 12.5,
  max_lora_steps: 150,
  recommended_lora_rank: 8,
  recommended_lora_steps: 60,
};

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("voice-studio-theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [sysPrefsOpen, setSysPrefsOpen] = useState<boolean>(
    () => localStorage.getItem("voice-studio-sys-prefs-open") === "true",
  );
  const [appVersion, setAppVersion] = useState<string>(
    typeof __APP_VERSION__ === "string" && __APP_VERSION__ ? __APP_VERSION__ : "0.3.1",
  );
  const [activeTab, setActiveTab] = useState<ActiveTab>("library");

  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [takes, setTakes] = useState<AudioTake[]>([]);
  const [projects, setProjects] = useState<ScriptProject[]>([]);
  const [prompts, setPrompts] = useState<RecordingPrompt[]>([]);
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [limits, setLimits] = useState<SystemLimits>(FALLBACK_LIMITS);
  const [speechStatus, setSpeechStatus] = useState<SpeechStatus | null>(null);
  const [jobs, setJobs] = useState<StudioJob[]>([]);

  const [selectedTakeId, setSelectedTakeId] = useState<string | null>(null);
  const [quickVoiceId, setQuickVoiceId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [loading, setLoading] = useState(true);

  const completedJobsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("voice-studio-theme", theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem("voice-studio-sys-prefs-open", sysPrefsOpen ? "true" : "false");
  }, [sysPrefsOpen]);

  const refreshAll = useCallback(async () => {
    try {
      const [healthRes, voicesRes, takesRes, projectsRes, jobsRes] = await Promise.allSettled([
        api.health(),
        api.listVoices(),
        api.listTakes(),
        api.listProjects(),
        api.listJobs(),
      ]);

      let anySucceeded = false;
      if (healthRes.status === "fulfilled") {
        anySucceeded = true;
        setEngine(healthRes.value.engine);
        if (healthRes.value.version) setAppVersion(healthRes.value.version.replace(/^v/, ""));
        if (healthRes.value.hardware) setHardware(healthRes.value.hardware);
        if (healthRes.value.limits) setLimits(healthRes.value.limits);
        if (healthRes.value.speech) setSpeechStatus(healthRes.value.speech);
      }
      if (voicesRes.status === "fulfilled") {
        anySucceeded = true;
        setVoices(voicesRes.value.voices);
      }
      if (takesRes.status === "fulfilled") {
        anySucceeded = true;
        setTakes(takesRes.value.takes);
        setSelectedTakeId((prev) => prev ?? takesRes.value.takes[0]?.id ?? null);
      }
      if (projectsRes.status === "fulfilled") {
        anySucceeded = true;
        setProjects(projectsRes.value.projects);
      }
      if (jobsRes.status === "fulfilled") {
        anySucceeded = true;
        setJobs(jobsRes.value.jobs);
      }

      if (anySucceeded) {
        setBackendOffline((wasOffline) => {
          if (wasOffline) setErrorMsg(null);
          return false;
        });
      } else {
        setBackendOffline(true);
        const reason =
          healthRes.status === "rejected" && healthRes.reason instanceof Error
            ? healthRes.reason.message
            : "Reconnecting to local Voice Studio backend...";
        setErrorMsg(reason);
      }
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

  // Auto-reconnect within 2 seconds whenever the backend restarts
  useEffect(() => {
    if (!backendOffline) return;
    const retry = window.setInterval(() => {
      void refreshAll();
      void api
        .prompts()
        .then((res) => setPrompts(res.prompts))
        .catch(() => {});
    }, 2000);
    return () => window.clearInterval(retry);
  }, [backendOffline, refreshAll]);

  const activeJobs = useMemo(
    () =>
      jobs
        .filter((j) => j.status === "queued" || j.status === "running")
        .sort((a, b) => (a.status === "running" ? 0 : 1) - (b.status === "running" ? 0 : 1)),
    [jobs],
  );

  // Poll /api/jobs only while at least one job is queued or running (0% idle CPU)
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

  const handleCancelJob = async (jobId: string) => {
    try {
      const res = await api.cancelJob(jobId);
      setJobs((prev) => prev.map((j) => (j.id === jobId ? res.job : j)));
      setEngine(res.engine);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to cancel job.");
    }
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

  const handleOpenFineTunerForVoice = (voiceId: string) => {
    const matchingTake = takes.find((t) => t.voice_id === voiceId);
    if (matchingTake) {
      setSelectedTakeId(matchingTake.id);
      setActiveTab("finetune");
    } else {
      setQuickVoiceId(voiceId);
      setActiveTab("quick");
    }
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
          <p className="brand-subtitle">Local Neural Voice Synthesis</p>
        </div>

        <nav className="nav-list">
          <button
            type="button"
            className={`nav-btn${activeTab === "library" ? " active" : ""}`}
            onClick={() => setActiveTab("library")}
          >
            <span>Voices</span>
            <span className="nav-badge tabular">{voices.length}</span>
          </button>

          <button
            type="button"
            className={`nav-btn${activeTab === "quick" ? " active" : ""}`}
            onClick={() => setActiveTab("quick")}
          >
            <span>Quick Generate</span>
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
            className={`nav-btn${activeTab === "finetune" ? " active" : ""}`}
            onClick={() => setActiveTab("finetune")}
          >
            <span>Enhance Words</span>
            <span className="nav-badge tabular">{takes.length}</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <section className="sys-prefs-card" aria-label="System Preferences">
            <button
              type="button"
              className="sys-prefs-toggle"
              aria-expanded={sysPrefsOpen}
              aria-controls="system-preferences-panel"
              onClick={() => setSysPrefsOpen((open) => !open)}
            >
              <span className="sys-prefs-title-wrap">
                <span
                  className={`sys-prefs-indicator${engine?.busy ? " busy" : engine?.loaded ? " loaded" : ""}`}
                  title={engine?.busy ? "Engine Active" : engine?.loaded ? "Engine Ready" : "Engine Standby"}
                  aria-hidden="true"
                />
                <span className="sys-prefs-title">System Preferences</span>
              </span>
              <span className="sys-prefs-right">
                <span className="sys-prefs-version mono">v{appVersion}</span>
                <svg
                  className={`sys-prefs-chevron${sysPrefsOpen ? " open" : ""}`}
                  width="12"
                  height="12"
                  viewBox="0 0 12 12"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M3 4.5L6 7.5L9 4.5"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </span>
            </button>

            {sysPrefsOpen && (
              <div id="system-preferences-panel" className="sys-prefs-panel" aria-live="polite">
                <div className="sys-prefs-group">
                  <span className="sys-prefs-label">Appearance</span>
                  <div className="theme-segmented" role="group" aria-label="Appearance">
                    <button
                      type="button"
                      className={theme === "light" ? "active" : ""}
                      aria-pressed={theme === "light"}
                      onClick={() => setTheme("light")}
                    >
                      Light
                    </button>
                    <button
                      type="button"
                      className={theme === "dark" ? "active" : ""}
                      aria-pressed={theme === "dark"}
                      onClick={() => setTheme("dark")}
                    >
                      Dark
                    </button>
                  </div>
                </div>

                <div className="sys-prefs-divider" />

                <div className="sys-prefs-group">
                  <div className="engine-header">
                    <span className="sys-prefs-label">Verbose</span>
                    <span
                      className={`status-pill${engine?.busy ? " busy" : engine?.loaded ? " loaded" : ""}`}
                    >
                      <span className="status-dot" aria-hidden="true" />
                      {engine?.busy ? "Active" : engine?.loaded ? "Ready" : "Standby"}
                    </span>
                  </div>

                  <div className="hardware-meta">
                    {hardware ? (
                      <>
                        <span>
                          <strong>{hardware.chip}</strong> ·{" "}
                          <span className="mono">{hardware.memory_gb} GB</span> {hardware.memory_kind}
                        </span>
                        <span className="mono">
                          Safe cap: {limits.max_safe_ref_sec}s ref · {limits.max_safe_edit_sec}s edit
                        </span>
                      </>
                    ) : (
                      <span className="mono">Safe cap: {limits.max_safe_ref_sec}s ref</span>
                    )}
                    <span>
                      {speechStatus?.available
                        ? "Apple SpeechAnalyzer ready"
                        : "Manual transcript mode"}
                    </span>
                    <span style={{ color: "var(--text-muted)" }}>
                      {engine?.loaded
                        ? `Model on ${engine.device}${engine.active_lora ? " · LoRA" : ""}`
                        : "0 MB model RAM until needed"}
                    </span>
                    <span className="mono" style={{ color: "var(--text-muted)" }}>
                      Release v{appVersion}
                    </span>
                  </div>

                  {engine?.loaded && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={engine.busy}
                      onClick={() => void handleUnloadEngine()}
                    >
                      Release Memory
                    </button>
                  )}
                </div>
              </div>
            )}
          </section>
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
                  ? "Enhancing Words"
                  : activeJobs[0].kind === "lora_train"
                    ? `Training Voice LoRA${typeof activeJobs[0].meta?.voice_name === "string" ? ` (${activeJobs[0].meta.voice_name})` : ""}`
                    : "Synthesizing"}
              </strong>{" "}
              · {activeJobs[0].message}
              {activeJobs.length > 1 ? ` (+${activeJobs.length - 1} queued)` : ""}
            </div>
            <div className="row" style={{ gap: "10px" }}>
              <span className="mono">{activeJobs[0].elapsed_sec.toFixed(1)}s</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void handleCancelJob(activeJobs[0].id)}
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {loading ? (
          <div className="card">Loading studio workspace...</div>
        ) : (
          <>
            {activeTab === "library" && (
              <VoiceLibraryView
                voices={voices}
                prompts={prompts}
                limits={limits}
                hardware={hardware}
                speechAvailable={Boolean(speechStatus?.available)}
                activeJobs={activeJobs}
                isBusy={isBusy}
                onRefresh={refreshAll}
                onJobCreated={handleJobCreated}
                onUseVoiceInQuick={handleUseVoiceInQuick}
                onOpenWordEnhance={handleOpenFineTunerForVoice}
                onError={setErrorMsg}
              />
            )}

            {activeTab === "quick" && (
              <QuickGenerateView
                voices={voices}
                takes={takes}
                limits={limits}
                initialVoiceId={quickVoiceId}
                onJobCreated={handleJobCreated}
                onOpenFineTuner={handleOpenFineTuner}
                onDeleteTake={handleDeleteTake}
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

            {activeTab === "finetune" && (
              <WordFineTunerView
                takes={takes}
                voices={voices}
                limits={limits}
                speechAvailable={Boolean(speechStatus?.available)}
                selectedTakeId={selectedTakeId}
                onSelectTake={setSelectedTakeId}
                onJobCreated={handleJobCreated}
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
