import { create } from "zustand";
import type { JobRecord } from "../api/types";

export type ThemeMode = "system" | "light" | "dark";

export interface ToastMessage {
  id: string;
  tone: "info" | "success" | "error";
  text: string;
}

interface AppState {
  theme: ThemeMode;
  setTheme: (mode: ThemeMode) => void;
  jobs: JobRecord[];
  setJobs: (jobs: JobRecord[]) => void;
  upsertJob: (job: JobRecord) => void;
  appendJobLog: (jobId: string, line: string) => void;
  toasts: ToastMessage[];
  pushToast: (text: string, tone?: ToastMessage["tone"]) => void;
  dismissToast: (id: string) => void;
}

function getInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem("ovd-theme");
    if (saved === "light" || saved === "dark" || saved === "system") return saved;
  } catch {
    // ignore
  }
  return "system";
}

export function applyThemeToDom(mode: ThemeMode) {
  const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  const resolved = mode === "system" ? (prefersDark ? "dark" : "light") : mode;
  document.documentElement.setAttribute("data-theme", resolved);
}

export const useAppStore = create<AppState>((set) => ({
  theme: getInitialTheme(),
  setTheme: (mode) => {
    try {
      localStorage.setItem("ovd-theme", mode);
    } catch {
      // ignore
    }
    applyThemeToDom(mode);
    set({ theme: mode });
  },
  jobs: [],
  setJobs: (jobs) => set({ jobs }),
  upsertJob: (job) =>
    set((state) => {
      const idx = state.jobs.findIndex((j) => j.job_id === job.job_id);
      if (idx === -1) {
        return { jobs: [job, ...state.jobs].slice(0, 30) };
      }
      const next = [...state.jobs];
      next[idx] = job;
      return { jobs: next };
    }),
  appendJobLog: (jobId, line) =>
    set((state) => {
      const idx = state.jobs.findIndex((j) => j.job_id === jobId);
      if (idx === -1) return state;
      const next = [...state.jobs];
      const existing = next[idx];
      next[idx] = {
        ...existing,
        logs: [...existing.logs.slice(-399), line],
      };
      return { jobs: next };
    }),
  toasts: [],
  pushToast: (text, tone = "info") => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    set((state) => ({ toasts: [...state.toasts.slice(-2), { id, tone, text }] }));
    window.setTimeout(() => {
      set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) }));
    }, 3400);
  },
  dismissToast: (id) => set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) })),
}));
