import type {
  JobKind,
  JobRecord,
  ProjectConfig,
  ProjectDetail,
  ProjectSummary,
  ReviewPayload,
  SegmentPatchItem,
  SniffResult,
  StageId,
  SubtitleStyle,
  SystemInfo,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });
  if (!resp.ok) {
    let msg = `请求失败 (${resp.status})`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data?.detail) msg = data.detail;
    } catch {
      const txt = await resp.text();
      if (txt) msg = txt.slice(0, 200);
    }
    throw new Error(msg);
  }
  return (await resp.json()) as T;
}

export const api = {
  getSystemInfo: () => requestJson<SystemInfo>("/api/system/info"),

  pickLocalFile: () =>
    requestJson<{ cancelled: boolean; path: string | null; filename?: string }>(
      "/api/system/pick-file",
      { method: "POST" },
    ),

  revealPath: (path: string) =>
    requestJson<{ ok: boolean }>("/api/system/reveal", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  sniffRemote: (payload: {
    url: string;
    part?: number | null;
    cookies_from_browser?: string | null;
    cookie_string?: string | null;
  }) =>
    requestJson<SniffResult>("/api/fetch/sniff", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  uploadLocalVideo: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<{ path: string; filename: string }>("/api/projects/upload", {
      method: "POST",
      body: fd,
    });
  },

  listProjects: () => requestJson<ProjectSummary[]>("/api/projects"),

  getProject: (projectId: string) =>
    requestJson<ProjectDetail>(`/api/projects/${encodeURIComponent(projectId)}`),

  createProject: (payload: {
    title?: string;
    source_type: "local" | "remote";
    source_uri: string;
    cover_url?: string | null;
    config: Partial<ProjectConfig>;
    auto_start: boolean;
  }) =>
    requestJson<ProjectDetail>("/api/projects", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  deleteProject: (projectId: string) =>
    requestJson<{ deleted: boolean }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    }),

  getReview: (projectId: string) =>
    requestJson<ReviewPayload>(`/api/projects/${encodeURIComponent(projectId)}/review`),

  patchSegments: (projectId: string, segments: SegmentPatchItem[]) =>
    requestJson<ReviewPayload>(`/api/projects/${encodeURIComponent(projectId)}/segments`, {
      method: "PATCH",
      body: JSON.stringify({ segments }),
    }),

  patchGlossary: (projectId: string, glossary: Record<string, string>) =>
    requestJson<ReviewPayload>(`/api/projects/${encodeURIComponent(projectId)}/glossary`, {
      method: "PATCH",
      body: JSON.stringify({ glossary }),
    }),

  patchSpeakers: (projectId: string, speaker_names: Record<string, string>) =>
    requestJson<ReviewPayload>(`/api/projects/${encodeURIComponent(projectId)}/speakers`, {
      method: "PATCH",
      body: JSON.stringify({ speaker_names }),
    }),

  patchRenderSettings: (
    projectId: string,
    payload: {
      bilingual?: boolean;
      box_backdrop?: boolean;
      burn_subtitles?: boolean;
      video_bitrate?: string;
      subtitle_style?: SubtitleStyle;
    },
  ) =>
    requestJson<ReviewPayload>(`/api/projects/${encodeURIComponent(projectId)}/render-settings`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  startJob: (
    projectId: string,
    payload: {
      kind: JobKind;
      resume?: boolean;
      stop_after?: StageId | null;
      segment_ids?: string[] | null;
      auto_remix_render?: boolean;
      force_stages?: StageId[];
    },
  ) =>
    requestJson<JobRecord>(`/api/projects/${encodeURIComponent(projectId)}/jobs`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listJobs: () => requestJson<JobRecord[]>("/api/jobs"),

  cancelJob: (jobId: string) =>
    requestJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
};
