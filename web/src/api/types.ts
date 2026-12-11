export type SolutionMode = "full" | "dub" | "sub";
export type ContentCategory = "knowledge" | "drama" | "mixed";
export type StageId =
  | "01_ingest"
  | "02_separate"
  | "03_transcribe"
  | "04_translate"
  | "05_dub"
  | "06_mix"
  | "07a_detect_subs"
  | "07b_erase"
  | "08_render";
export type StageState = "pending" | "running" | "completed" | "stale" | "skipped" | "failed";
export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type JobKind =
  | "run_pipeline"
  | "fetch_and_run"
  | "retranslate"
  | "redub_segments"
  | "remix_and_render"
  | "rerender";

export interface StageStatus {
  stage_id: StageId;
  label: string;
  branch: "setup" | "audio" | "video" | "output";
  status: StageState;
  elapsed_sec: number | null;
  summary: string;
  artifact_paths: string[];
}

export interface SubtitleStyle {
  font_name: string;
  font_size_1080p: number;
  primary_color: string;
  outline_color: string;
  back_color: string;
  outline_width: number;
  shadow_depth: number;
  margin_v_ratio: number;
  bilingual: boolean;
  max_lines: number;
}

export interface ProjectConfig {
  solution: SolutionMode;
  source_lang: string;
  target_lang: string;
  category: ContentCategory;
  diarize: boolean;
  bilingual: boolean;
  box_backdrop: boolean;
  burn_subtitles: boolean;
  skip_separate: boolean;
  pause_after_translate: boolean;
  erase_hardsubs: boolean | null;
  erase_watermark: boolean;
  watermark_provider: string | null;
  watermark_box: string | null;
  erase_mode: "fast" | "clean";
  video_bitrate: string | null;
  glossary: Record<string, string>;
  subtitle_style: SubtitleStyle;
  separator_provider: string | null;
  asr_provider: string | null;
  translate_provider: string | null;
  translate_model: string | null;
  dub_provider: string | null;
  detect_provider: string | null;
  erase_provider: string | null;
  fetch_quality: string;
  fetch_codec: "auto" | "avc" | "hevc" | "av1";
  fetch_part: number | null;
  fetch_cookies_from_browser: string | null;
  fetch_cookie: string | null;
}

export interface MediaTracksInfo {
  source_video: string | null;
  clean_video: string | null;
  final_video: string | null;
  source_audio: string | null;
  vocals: string | null;
  bgm: string | null;
  dubbed_audio: string | null;
  srt_path: string | null;
  ass_path: string | null;
}

export interface ProjectSummary {
  project_id: string;
  title: string;
  dir_path: string;
  source_type: "local" | "remote";
  source_uri: string;
  solution: SolutionMode;
  source_lang: string;
  target_lang: string;
  category: ContentCategory;
  created_at: string;
  updated_at: string;
  duration_sec: number | null;
  width: number | null;
  height: number | null;
  thumbnail_url: string | null;
  total_elapsed_sec: number;
  estimated_cost_cny: number;
  stages: StageStatus[];
  completed_stages: number;
  total_stages: number;
  has_final_video: boolean;
  dirty_dub_count: number;
  stale_stages: string[];
  active_job_id: string | null;
  active_job_status: JobStatus | null;
  active_job_stage: string | null;
}

export interface ProjectDetail extends ProjectSummary {
  config: ProjectConfig;
  speaker_names: Record<string, string>;
  dirty_dub_segment_ids: string[];
  media_tracks: MediaTracksInfo;
}

export interface ReviewSegment {
  segment_id: string;
  index: number;
  start_sec: number;
  end_sec: number;
  aligned_start_sec: number | null;
  aligned_end_sec: number | null;
  speaker_id: string;
  source_text: string;
  translated_text: string;
  target_duration_sec: number;
  estimated_speed_ratio: number | null;
  applied_speed_ratio: number | null;
  dub_duration_sec: number | null;
  has_dub_audio: boolean;
  dub_audio_url: string | null;
  is_dirty: boolean;
}

export interface SpeakerView {
  speaker_id: string;
  display_name: string;
  duration_sec: number | null;
  estimated_snr_db: number | null;
  segment_count: number;
  has_ref_audio: boolean;
  ref_audio_url: string | null;
}

export interface ReviewPayload {
  project_id: string;
  source_lang: string;
  target_lang: string;
  has_transcript: boolean;
  has_translation: boolean;
  has_dub: boolean;
  has_mix: boolean;
  has_erase: boolean;
  has_render: boolean;
  segments: ReviewSegment[];
  speakers: SpeakerView[];
  glossary: Record<string, string>;
  dirty_dub_segment_ids: string[];
  stale_stages: string[];
  subtitle_style: SubtitleStyle;
  bilingual: boolean;
  box_backdrop: boolean;
  burn_subtitles: boolean;
  rendered_burn_subtitles?: boolean | null;
  video_bitrate: string | null;
  media_tracks: MediaTracksInfo;
}

export interface JobRecord {
  job_id: string;
  project_id: string;
  project_title: string;
  kind: JobKind;
  status: JobStatus;
  current_stage: string | null;
  progress: number;
  message: string;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  logs: string[];
  params: Record<string, unknown>;
}

export interface VideoPartInfo {
  part_number: number;
  part_id: string;
  title: string;
  duration_sec: number;
  width: number | null;
  height: number | null;
}

export interface RemoteVideoStream {
  quality_id: number;
  quality_label: string;
  width: number;
  height: number;
  fps: number;
  codec: string;
  bandwidth_bps: number;
}

export interface SniffResult {
  platform: string;
  provider: string;
  source_input: string;
  resolved_url: string;
  video_id: string;
  part_number: number;
  part_title: string;
  title: string;
  description: string;
  uploader: string;
  duration_sec: number;
  cover_url: string | null;
  proxied_cover_url?: string | null;
  auth_state: "guest" | "logged_in" | "vip";
  auth_source: string;
  auth_warning: string | null;
  parts: VideoPartInfo[];
  accept_descriptions: string[];
  video_streams: RemoteVideoStream[];
}

export interface ProviderOption {
  id: string;
  label: string;
  description: string;
  recommended: boolean;
  requires_clean_vocals: boolean;
}

export interface SystemInfo {
  platform: string;
  work_dir: string;
  ffmpeg_ready: boolean;
  llm_configured: boolean;
  hf_token_configured: boolean;
  providers: Record<string, string[]>;
  dub_providers?: ProviderOption[];
  defaults: Record<string, string>;
}

export interface SegmentPatchItem {
  segment_id: string;
  source_text?: string;
  translated_text?: string;
  speaker_id?: string;
}
