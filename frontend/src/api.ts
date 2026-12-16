import type {
  AudioConversion,
  AudioTake,
  EditRegion,
  EngineStatus,
  HealthResponse,
  RecordingPrompt,
  ScriptChunk,
  ScriptProject,
  StudioJob,
  TranscriptionResult,
  VoiceProfile,
  VoiceSnippet,
  WaveformData,
} from "./types";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  prompts: () => request<{ prompts: RecordingPrompt[] }>("/api/prompts"),
  unloadEngine: () =>
    request<{ unloaded: boolean; engine: EngineStatus }>("/api/engine/unload", {
      method: "POST",
    }),

  listVoices: () => request<{ voices: VoiceProfile[] }>("/api/voices"),
  createVoice: (formData: FormData) =>
    request<{
      voice: VoiceProfile;
      auto_transcribed?: boolean;
      auto_cropped?: boolean;
      auto_split_count?: number;
      added_snippets?: VoiceSnippet[];
    }>("/api/voices", {
      method: "POST",
      body: formData,
    }),
  updateVoice: (
    voiceId: string,
    payload: Partial<Pick<VoiceProfile, "name" | "ref_text" | "description" | "tags" | "is_default">>,
  ) =>
    request<{ voice: VoiceProfile }>(`/api/voices/${encodeURIComponent(voiceId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteVoice: (voiceId: string) =>
    request<{ deleted: string }>(`/api/voices/${encodeURIComponent(voiceId)}`, {
      method: "DELETE",
    }),
  voiceAudioUrl: (voiceId: string, cacheBust?: string) =>
    `/api/voices/${encodeURIComponent(voiceId)}/audio${cacheBust ? `?v=${encodeURIComponent(cacheBust)}` : ""}`,
  voiceOriginalAudioUrl: (voiceId: string, cacheBust?: string) =>
    `/api/voices/${encodeURIComponent(voiceId)}/original-audio${cacheBust ? `?v=${encodeURIComponent(cacheBust)}` : ""}`,
  voiceWaveform: (voiceId: string, bins = 180) =>
    request<WaveformData>(`/api/voices/${encodeURIComponent(voiceId)}/waveform?bins=${bins}`),

  transcribeAudioFile: (file: File | Blob, filename = "recording.wav", locale = "en-US") => {
    const form = new FormData();
    form.append("audio", file, file instanceof File ? file.name : filename);
    form.append("locale", locale);
    return request<{ transcription: TranscriptionResult }>("/api/tools/transcribe", {
      method: "POST",
      body: form,
    });
  },
  transcribeVoice: (
    voiceId: string,
    payload?: { locale?: string; start_sec?: number | null; end_sec?: number | null; apply?: boolean },
  ) =>
    request<{ transcription: TranscriptionResult; voice: VoiceProfile | null }>(
      `/api/voices/${encodeURIComponent(voiceId)}/transcribe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      },
    ),
  autoPrepareVoice: (voiceId: string, payload?: { locale?: string; apply_dsp?: boolean }) =>
    request<{
      voice: VoiceProfile;
      transcription: TranscriptionResult;
      cropped: boolean;
      split_count?: number;
      added_snippets?: VoiceSnippet[];
    }>(
      `/api/voices/${encodeURIComponent(voiceId)}/auto-prepare`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      },
    ),

  enhanceVoiceAudio: (
    voiceId: string,
    payload: {
      start_sec?: number | null;
      end_sec?: number | null;
      highpass_hz?: number;
      denoise_strength?: number;
      trim_silence?: boolean;
      target_rms?: number;
      from_original?: boolean;
      new_ref_text?: string | null;
      auto_transcribe?: boolean;
      locale?: string;
    },
  ) =>
    request<{ voice: VoiceProfile; auto_transcribed?: boolean }>(
      `/api/voices/${encodeURIComponent(voiceId)}/enhance-audio`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),
  revertVoiceAudio: (voiceId: string) =>
    request<{ voice: VoiceProfile }>(`/api/voices/${encodeURIComponent(voiceId)}/revert-audio`, {
      method: "POST",
    }),

  addVoiceSnippet: (voiceId: string, formData: FormData) =>
    request<{
      snippet: VoiceSnippet;
      snippets_added?: VoiceSnippet[];
      split_count?: number;
      voice: VoiceProfile;
    }>(
      `/api/voices/${encodeURIComponent(voiceId)}/snippets`,
      { method: "POST", body: formData },
    ),
  voiceSnippetAudioUrl: (voiceId: string, snippetId: string) =>
    `/api/voices/${encodeURIComponent(voiceId)}/snippets/${encodeURIComponent(snippetId)}/audio`,
  deleteVoiceSnippet: (voiceId: string, snippetId: string) =>
    request<{ deleted: string; voice: VoiceProfile }>(
      `/api/voices/${encodeURIComponent(voiceId)}/snippets/${encodeURIComponent(snippetId)}`,
      { method: "DELETE" },
    ),
  mergeVoiceSnippets: (
    voiceId: string,
    payload: {
      snippet_ids: string[];
      include_primary?: boolean;
      pause_seconds?: number;
    },
  ) =>
    request<{ voice: VoiceProfile }>(`/api/voices/${encodeURIComponent(voiceId)}/merge-snippets`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  trainVoiceLora: (
    voiceId: string,
    payload: {
      rank?: number;
      alpha?: number;
      steps?: number;
      learning_rate?: number;
      include_primary?: boolean;
      snippet_ids?: string[] | null;
      use_rl?: boolean;
      kl_beta?: number;
      auto_split_long?: boolean;
      auto_scale_steps?: boolean;
    },
  ) =>
    request<{ job: StudioJob; voice?: VoiceProfile; auto_split_added?: number }>(
      `/api/voices/${encodeURIComponent(voiceId)}/train-lora`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),
  updateVoiceLora: (
    voiceId: string,
    payload: { enabled?: boolean; scale?: number },
  ) =>
    request<{ voice: VoiceProfile }>(`/api/voices/${encodeURIComponent(voiceId)}/lora`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteVoiceLora: (voiceId: string) =>
    request<{ voice: VoiceProfile }>(`/api/voices/${encodeURIComponent(voiceId)}/lora`, {
      method: "DELETE",
    }),

  convertAudio: (file: File) => {
    const form = new FormData();
    form.append("audio", file);
    return request<{ conversion: AudioConversion }>("/api/tools/convert-audio", {
      method: "POST",
      body: form,
    });
  },
  convertedAudioUrl: (convId: string) =>
    `/api/tools/conversions/${encodeURIComponent(convId)}/audio`,
  convertedDownloadUrl: (convId: string) =>
    `/api/tools/conversions/${encodeURIComponent(convId)}/download`,

  listTakes: (params?: { voice_id?: string; project_id?: string }) => {
    const qs = new URLSearchParams();
    if (params?.voice_id) qs.set("voice_id", params.voice_id);
    if (params?.project_id) qs.set("project_id", params.project_id);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<{ takes: AudioTake[] }>(`/api/takes${suffix}`);
  },
  deleteTake: (takeId: string) =>
    request<{ deleted: string }>(`/api/takes/${encodeURIComponent(takeId)}`, {
      method: "DELETE",
    }),
  takeAudioUrl: (takeId: string) => `/api/takes/${encodeURIComponent(takeId)}/audio`,
  takeWaveform: (takeId: string, bins = 280) =>
    request<WaveformData>(`/api/takes/${encodeURIComponent(takeId)}/waveform?bins=${bins}`),
  transcribeTake: (takeId: string, payload?: { locale?: string }) =>
    request<{ transcription: TranscriptionResult }>(
      `/api/takes/${encodeURIComponent(takeId)}/transcribe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      },
    ),

  generate: (payload: {
    voice_id: string;
    text: string;
    seed?: number | null;
    speed?: number;
    cfg_strength?: number;
    nfe_step?: number;
    label?: string;
    project_id?: string | null;
    chunk_id?: string | null;
  }) =>
    request<{ job: StudioJob }>("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  fineTuneTake: (
    takeId: string,
    payload: {
      target_text: string;
      regions: EditRegion[];
      seed?: number | null;
      cfg_strength?: number;
      nfe_step?: number;
      label?: string;
      promote_to_chunk?: boolean;
    },
  ) =>
    request<{ job: StudioJob }>(`/api/takes/${encodeURIComponent(takeId)}/edit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listProjects: () => request<{ projects: ScriptProject[] }>("/api/projects"),
  createProject: (payload: {
    name: string;
    voice_id: string;
    pause_seconds?: number;
    chunks?: Array<{ text: string; seed?: number; speed?: number; nfe_step?: number }>;
  }) =>
    request<{ project: ScriptProject }>("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  updateProject: (
    projectId: string,
    payload: Partial<Pick<ScriptProject, "name" | "voice_id" | "pause_seconds">>,
  ) =>
    request<{ project: ScriptProject }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteProject: (projectId: string) =>
    request<{ deleted: string }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    }),
  addChunk: (
    projectId: string,
    payload: { text: string; seed?: number; speed?: number; cfg_strength?: number; nfe_step?: number },
  ) =>
    request<{ chunk: ScriptChunk }>(`/api/projects/${encodeURIComponent(projectId)}/chunks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  updateChunk: (
    projectId: string,
    chunkId: string,
    payload: Partial<Pick<ScriptChunk, "text" | "seed" | "speed" | "cfg_strength" | "nfe_step" | "active_take_id">>,
  ) =>
    request<{ chunk: ScriptChunk }>(
      `/api/projects/${encodeURIComponent(projectId)}/chunks/${encodeURIComponent(chunkId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),
  deleteChunk: (projectId: string, chunkId: string) =>
    request<{ deleted: string }>(
      `/api/projects/${encodeURIComponent(projectId)}/chunks/${encodeURIComponent(chunkId)}`,
      { method: "DELETE" },
    ),
  stitchProject: (projectId: string, pauseSeconds?: number) =>
    request<{
      project: ScriptProject;
      stitched_duration_sec: number;
      sample_rate: number;
      included_count: number;
      missing_chunks: number[];
    }>(`/api/projects/${encodeURIComponent(projectId)}/stitch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pause_seconds: pauseSeconds }),
    }),
  stitchedAudioUrl: (projectId: string, cacheBust?: string) =>
    `/api/projects/${encodeURIComponent(projectId)}/stitched${cacheBust ? `?v=${encodeURIComponent(cacheBust)}` : ""}`,

  listJobs: () => request<{ jobs: StudioJob[]; engine: EngineStatus }>("/api/jobs"),
  cancelJob: (jobId: string) =>
    request<{ job: StudioJob; engine: EngineStatus }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
};
