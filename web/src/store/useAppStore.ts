import { create } from "zustand";
import type { JobRecord } from "../api/types";

export interface ToastMessage {
  id: string;
  tone: "info" | "success" | "error";
  text: string;
}

const THEME_STORAGE_KEY = "ovd_studio_theme";

function getInitialIsDarkMode(): boolean {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "dark") return true;
    if (saved === "light") return false;
    const legacy = localStorage.getItem("ovd-theme");
    if (legacy === "dark") return true;
    if (legacy === "light") return false;
  } catch {
    // ignore storage failures
  }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
}

export function applyDarkClassToDom(isDark: boolean) {
  document.documentElement.classList.toggle("dark", isDark);
  document.documentElement.style.colorScheme = isDark ? "dark" : "light";
  try {
    localStorage.setItem(THEME_STORAGE_KEY, isDark ? "dark" : "light");
  } catch {
    // ignore storage failures
  }
}

interface AppState {
  isDarkMode: boolean;
  setDarkMode: (dark: boolean) => void;
  toggleTheme: () => void;
  jobs: JobRecord[];
  setJobs: (jobs: JobRecord[]) => void;
  upsertJob: (job: JobRecord) => void;
  appendJobLog: (jobId: string, line: string) => void;
  toasts: ToastMessage[];
  pushToast: (text: string, tone?: ToastMessage["tone"]) => void;
  dismissToast: (id: string) => void;
}

export const useAppStore = create<AppState>((set) => ({
  isDarkMode: getInitialIsDarkMode(),
  setDarkMode: (dark) => {
    applyDarkClassToDom(dark);
    set({ isDarkMode: dark });
  },
  toggleTheme: () =>
    set((state) => {
      const next = !state.isDarkMode;
      applyDarkClassToDom(next);
      return { isDarkMode: next };
    }),
  jobs: [],
  setJobs: (jobs) => set({ jobs }),
  upsertJob: (job) =>
    set((state) => {
      const idx = state.jobs.findIndex((j) => j.job_id === job.job_id);
      if (idx === -1) {
        return { jobs: [job, ...state.jobs].slice(0, 50) };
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
    }, 3500);
  },
  dismissToast: (id) => set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) })),
}));
