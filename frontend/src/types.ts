export interface EngineStatus {
  model: string;
  loaded: boolean;
  busy: boolean;
  device: string;
  idle_seconds: number | null;
  idle_timeout_seconds: number;
  active_lora?: string | null;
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

export interface VoiceSnippet {
  id: string;
  label: string;
  text: string;
  audio_filename: string;
  duration_sec: number;
  sample_rate: number;
  source_format: string;
  created_at: string;
}

export interface LoraAdapterMeta {
  filename: string;
  rank: number;
  alpha: number;
  steps: number;
  learning_rate: number;
  adapter_count: number;
  trainable_params: number;
  snippet_count: number;
  total_audio_sec: number;
  final_loss: number;
  best_loss: number;
  elapsed_sec: number;
  size_kb: number;
  device: string;
  enabled: boolean;
  scale: number;
  trained_at: string;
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
  enhanced: boolean;
  original_audio_filename: string | null;
  snippets: VoiceSnippet[];
  lora_adapter: LoraAdapterMeta | null;
  created_at: string;
  updated_at: string;
}

export interface AudioConversion {
  id: string;
  original_name: string;
  download_name: string;
  filename: string;
  duration_sec: number;
  sample_rate: number;
  size_bytes: number;
  waveform: WaveformData;
  created_at: string;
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
  kind: "generate" | "word_edit" | "lora_train";
  status: "queued" | "running" | "completed" | "failed";
  message: string;
  meta: Record<string, unknown>;
  result: {
    take?: AudioTake;
    voice?: VoiceProfile;
    lora_adapter?: LoraAdapterMeta;
  } | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  elapsed_sec: number;
}

export type ActiveTab = "library" | "finetune" | "scripts" | "quick";
