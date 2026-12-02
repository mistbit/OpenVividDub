import {
  Activity,
  ChevronLeft,
  Monitor,
  Moon,
  Plus,
  Square,
  Sun,
  Waves,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { type ThemeMode, useAppStore } from "../store/useAppStore";
import { jobKindLabel } from "../utils/format";

interface AppHeaderProps {
  activeProjectTitle?: string;
  onBackHome?: () => void;
  onOpenNewProject: () => void;
  onSelectProject: (projectId: string) => void;
}

export function AppHeader({
  activeProjectTitle,
  onBackHome,
  onOpenNewProject,
  onSelectProject,
}: AppHeaderProps) {
  const jobs = useAppStore((s) => s.jobs);
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);
  const pushToast = useAppStore((s) => s.pushToast);

  const [queueOpen, setQueueOpen] = useState(false);
  const popRef = useRef<HTMLDivElement>(null);

  const runningJob = jobs.find((j) => j.status === "running");
  const queuedJobs = jobs.filter((j) => j.status === "queued");
  const activeCount = (runningJob ? 1 : 0) + queuedJobs.length;

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (popRef.current && !popRef.current.contains(e.target as Node)) {
        setQueueOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const cycleTheme = () => {
    const order: ThemeMode[] = ["system", "light", "dark"];
    const next = order[(order.indexOf(theme) + 1) % order.length];
    setTheme(next);
  };

  const ThemeIcon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;
  const themeTitle =
    theme === "light" ? "浅色外观" : theme === "dark" ? "深色外观" : "跟随系统外观";

  const handleCancel = async (jobId: string) => {
    try {
      await api.cancelJob(jobId);
      pushToast("已发送停止指令", "info");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "取消任务失败", "error");
    }
  };

  return (
    <header
      className="glass-bar sticky top-0 z-40 h-14 w-full"
      style={{ borderBottom: "1px solid var(--border-subtle)" }}
    >
      <div className="mx-auto flex h-full max-w-[1600px] items-center justify-between px-5">
        {/* Left: Brand or Breadcrumb */}
        <div className="flex min-w-0 items-center gap-3">
          {onBackHome ? (
            <button
              type="button"
              onClick={onBackHome}
              className="flex cursor-pointer items-center gap-1 rounded-full py-1.5 pr-3 pl-2 text-[13px] font-medium transition hover:opacity-80"
              style={{
                background: "var(--bg-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <ChevronLeft className="h-4 w-4" strokeWidth={2} />
              <span>项目</span>
            </button>
          ) : (
            <div className="flex items-center gap-2.5">
              <div
                className="flex h-8 w-8 items-center justify-center rounded-[10px]"
                style={{
                  background: "var(--accent)",
                  color: "#ffffff",
                  boxShadow: "0 2px 8px rgba(0, 113, 227, 0.28)",
                }}
              >
                <Waves className="h-4 w-4" strokeWidth={2.2} />
              </div>
              <div className="flex items-baseline gap-2">
                <span className="text-[15px] font-semibold tracking-tight">OpenVividDub</span>
                <span
                  className="text-xs font-medium"
                  style={{ color: "var(--text-tertiary)" }}
                >
                  Studio
                </span>
              </div>
            </div>
          )}

          {activeProjectTitle && (
            <>
              <span style={{ color: "var(--border-strong)" }}>/</span>
              <h1 className="truncate text-[14px] font-semibold tracking-tight">
                {activeProjectTitle}
              </h1>
            </>
          )}
        </div>

        {/* Right: Queue Status Pill + Theme + New Project */}
        <div className="flex items-center gap-2.5">
          {/* Task Queue Pill */}
          <div className="relative" ref={popRef}>
            <button
              type="button"
              onClick={() => setQueueOpen((v) => !v)}
              className="flex cursor-pointer items-center gap-2 rounded-full px-3 py-1.5 text-[12.5px] font-medium transition"
              style={{
                background: activeCount > 0 ? "var(--accent-soft)" : "var(--bg-subtle)",
                color: activeCount > 0 ? "var(--accent)" : "var(--text-secondary)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              {runningJob ? (
                <span
                  className="animate-pulse-dot h-2 w-2 rounded-full"
                  style={{ background: "var(--accent)" }}
                />
              ) : (
                <Activity className="h-3.5 w-3.5" strokeWidth={1.8} />
              )}
              <span className="max-w-[200px] truncate">
                {runningJob
                  ? `${runningJob.message} (${Math.round(runningJob.progress * 100)}%)`
                  : activeCount > 0
                    ? `${activeCount} 个任务排队中`
                    : "本地引擎空闲"}
              </span>
            </button>

            {queueOpen && (
              <div
                className="apple-card absolute right-0 mt-2 w-[360px] rounded-2xl p-3.5"
                style={{ boxShadow: "var(--shadow-sheet)" }}
              >
                <div className="mb-2.5 flex items-center justify-between px-1">
                  <span className="text-[13px] font-semibold">本地算力任务队列</span>
                  <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                    单机串行 · 防内存溢出
                  </span>
                </div>
                {jobs.length === 0 ? (
                  <p
                    className="py-6 text-center text-xs"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    暂无任务记录
                  </p>
                ) : (
                  <div className="max-h-[340px] space-y-2 overflow-y-auto pr-0.5">
                    {jobs.slice(0, 8).map((job) => {
                      const isLive = job.status === "running" || job.status === "queued";
                      return (
                        <div
                          key={job.job_id}
                          className="rounded-xl p-2.5 transition"
                          style={{
                            background: "var(--bg-canvas)",
                            border: "1px solid var(--border-subtle)",
                          }}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <button
                              type="button"
                              onClick={() => {
                                onSelectProject(job.project_id);
                                setQueueOpen(false);
                              }}
                              className="min-w-0 cursor-pointer text-left"
                            >
                              <div className="truncate text-[13px] font-medium hover:underline">
                                {job.project_title}
                              </div>
                              <div
                                className="mt-0.5 text-[11.5px]"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                {jobKindLabel(job.kind)} · {job.message}
                              </div>
                            </button>
                            {isLive ? (
                              <button
                                type="button"
                                onClick={() => handleCancel(job.job_id)}
                                title="停止任务"
                                className="shrink-0 cursor-pointer rounded-full p-1.5 transition"
                                style={{
                                  background: "var(--danger-soft)",
                                  color: "var(--danger)",
                                }}
                              >
                                <Square className="h-3 w-3 fill-current" />
                              </button>
                            ) : (
                              <span
                                className="shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium"
                                style={{
                                  background:
                                    job.status === "completed"
                                      ? "var(--success-soft)"
                                      : job.status === "failed"
                                        ? "var(--danger-soft)"
                                        : "var(--bg-subtle)",
                                  color:
                                    job.status === "completed"
                                      ? "var(--success)"
                                      : job.status === "failed"
                                        ? "var(--danger)"
                                        : "var(--text-secondary)",
                                }}
                              >
                                {job.status === "completed"
                                  ? "已完成"
                                  : job.status === "failed"
                                    ? "失败"
                                    : "已取消"}
                              </span>
                            )}
                          </div>
                          {job.status === "running" && (
                            <div
                              className="mt-2 h-1 w-full overflow-hidden rounded-full"
                              style={{ background: "var(--bg-subtle)" }}
                            >
                              <div
                                className="h-full rounded-full transition-all duration-300"
                                style={{
                                  width: `${Math.max(4, Math.round(job.progress * 100))}%`,
                                  background: "var(--accent)",
                                }}
                              />
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={cycleTheme}
            title={themeTitle}
            aria-label={themeTitle}
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full transition"
            style={{
              background: "var(--bg-subtle)",
              color: "var(--text-secondary)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <ThemeIcon className="h-4 w-4" strokeWidth={1.75} />
          </button>

          {/* Primary Action */}
          <button
            type="button"
            onClick={onOpenNewProject}
            className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-medium text-white transition active:scale-[0.98]"
            style={{
              background: "var(--accent)",
              boxShadow: "0 1px 3px rgba(0, 113, 227, 0.3)",
            }}
          >
            <Plus className="h-4 w-4" strokeWidth={2.2} />
            <span>新建项目</span>
          </button>
        </div>
      </div>
    </header>
  );
}
