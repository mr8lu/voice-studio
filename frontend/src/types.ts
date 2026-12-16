export interface EngineStatus {
  model: string;
  loaded: boolean;
  busy: boolean;
  device: string;
  idle_seconds: number | null;
  idle_timeout_seconds: number;
}

export interface HealthResponse {
  status: string;
  engine: EngineStatus;
  counts: {
    voices: number;
    takes: number;
    projects: number;
  };
}

export interface RecordingPrompt {
  id: string;
  title: string;
  mood: string;
  text: string;
}

export interface VoiceProfile {
  id: string;
  name: string;
  description: string;
  tags: string[];
  ref_text: string;
  audio_filename: string;
  duration_sec: number;
  sample_rate: number;
  is_default: boolean;
  created_at: string;
  updated_at: string;
}

export interface EditRegion {
  start_sec: number;
  end_sec: number;
  fix_duration_sec?: number | null;
}

export interface AudioTake {
  id: string;
  voice_id: string;
  project_id: string | null;
  chunk_id: string | null;
  source_take_id: string | null;
  edit_regions: EditRegion[];
  text: string;
  audio_filename: string;
  duration_sec: number;
  sample_rate: number;
  seed: number;
  speed: number;
  cfg_strength: number;
  nfe_step: number;
  label: string;
  created_at: string;
}

export interface ScriptChunk {
  id: string;
  text: string;
  seed: number;
  speed: number;
  cfg_strength: number;
  nfe_step: number;
  active_take_id: string | null;
  take_ids: string[];
}

export interface ScriptProject {
  id: string;
  name: string;
  voice_id: string;
  pause_seconds: number;
  chunks: ScriptChunk[];
  stitched_filename: string | null;
  stitched_duration_sec: number | null;
  created_at: string;
  updated_at: string;
}

export interface WaveformData {
  peaks: number[];
  duration_sec: number;
  sample_rate: number;
}

export interface StudioJob {
  id: string;
  kind: "generate" | "word_edit";
  status: "queued" | "running" | "completed" | "failed";
  message: string;
  meta: Record<string, unknown>;
  result: { take?: AudioTake } | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  elapsed_sec: number;
}

export type ActiveTab = "library" | "finetune" | "scripts" | "quick";
