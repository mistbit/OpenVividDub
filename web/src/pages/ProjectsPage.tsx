import {
  CheckCircle2,
  Clock,
  Film,
  FolderOpen,
  Globe,
  Loader2,
  Plus,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { ProjectSummary, SystemInfo } from "../api/types";
import { SegmentedControl } from "../components/SegmentedControl";
import { useAppStore } from "../store/useAppStore";
import {
  categoryLabel,
  formatCostCny,
  formatDurationCompact,
  formatRelativeTime,
  solutionLabel,
} from "../utils/format";

interface ProjectsPageProps {
  projects: ProjectSummary[];
  loading: boolean;
  systemInfo?: SystemInfo;
  onOpenProject: (projectId: string) => void;
  onOpenNewProject: () => void;
  onDeleted: () => void;
}

export function ProjectsPage({
  projects,
  loading,
  systemInfo,
  onOpenProject,
  onOpenNewProject,
  onDeleted,
}: ProjectsPageProps) {
  const pushToast = useAppStore((s) => s.pushToast);
  const [filter, setFilter] = useState<"all" | "active" | "done">("all");
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const counts = useMemo(() => {
    const done = projects.filter((p) => p.has_final_video && p.stale_stages.length === 0).length;
    return {
      all: projects.length,
      active: projects.length - done,
      done,
    };
  }, [projects]);

  const filtered = useMemo(() => {
    if (filter === "done") {
      return projects.filter((p) => p.has_final_video && p.stale_stages.length === 0);
    }
    if (filter === "active") {
      return projects.filter((p) => !p.has_final_video || p.stale_stages.length > 0);
    }
    return projects;
  }, [projects, filter]);

  const handleDelete = async (e: React.MouseEvent, proj: ProjectSummary) => {
    e.stopPropagation();
    const confirmed = window.confirm(
      `确定删除项目「${proj.title}」及其工作目录吗？此操作不可撤销。`,
    );
    if (!confirmed) return;
    setDeletingId(proj.project_id);
    try {
      await api.deleteProject(proj.project_id);
      pushToast(`已删除「${proj.title}」`, "info");
      onDeleted();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "删除失败", "error");
    } finally {
      setDeletingId(null);
    }
  };

  const handleReveal = (e: React.MouseEvent, dirPath: string) => {
    e.stopPropagation();
    void api.revealPath(dirPath);
  };

  return (
    <main className="mx-auto w-full max-w-[1200px] px-6 py-8">
      {/* Minimal Apple-like Page Header */}
      <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-[28px] font-semibold tracking-tight">视频本地化工作台</h1>
          <div
            className="mt-1.5 flex flex-wrap items-center gap-2.5 text-[13px]"
            style={{ color: "var(--text-secondary)" }}
          >
            <span>本地优先的配音克隆、硬字幕擦除与排版引擎</span>
            {systemInfo && (
              <span className="inline-flex items-center gap-1.5 text-[12px]">
                <span style={{ color: "var(--border-strong)" }}>·</span>
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{
                    background: systemInfo.ffmpeg_ready ? "var(--success)" : "var(--danger)",
                  }}
                />
                <span>{systemInfo.ffmpeg_ready ? "FFmpeg 就绪" : "缺少 FFmpeg"}</span>
                <span style={{ color: "var(--border-strong)" }}>·</span>
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{
                    background: systemInfo.llm_configured ? "var(--success)" : "var(--warning)",
                  }}
                />
                <span>{systemInfo.llm_configured ? "翻译 API 已配置" : "翻译 Key 未配置"}</span>
              </span>
            )}
          </div>
        </div>

        <SegmentedControl
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: "全部", badge: counts.all },
            { value: "active", label: "进行中", badge: counts.active },
            { value: "done", label: "已完成", badge: counts.done },
          ]}
        />
      </div>

      {/* Loading Skeleton */}
      {loading && projects.length === 0 ? (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {[1, 2, 3].map((n) => (
            <div
              key={n}
              className="apple-card h-[290px] animate-pulse rounded-[18px]"
              style={{ opacity: 0.6 }}
            />
          ))}
        </div>
      ) : filtered.length === 0 ? (
        /* Clean Empty State */
        <div className="apple-card flex flex-col items-center justify-center rounded-[24px] px-6 py-20 text-center">
          <div
            className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl"
            style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
          >
            <Sparkles className="h-6 w-6" strokeWidth={1.8} />
          </div>
          <h2 className="text-[18px] font-semibold tracking-tight">
            {projects.length === 0 ? "开始你的第一个出海视频项目" : "当前分组暂无项目"}
          </h2>
          <p
            className="mt-1.5 max-w-md text-[13.5px] leading-relaxed"
            style={{ color: "var(--text-secondary)" }}
          >
            导入本机视频或直接粘贴 B 站链接嗅探画质，自动完成分离、转写、翻译、音色克隆配音、硬字幕擦除与成片压制。
          </p>
          <button
            type="button"
            onClick={onOpenNewProject}
            className="mt-6 flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-2.5 text-[13.5px] font-medium text-white transition active:scale-[0.98]"
            style={{
              background: "var(--accent)",
              boxShadow: "0 2px 10px rgba(0, 113, 227, 0.3)",
            }}
          >
            <Plus className="h-4 w-4" strokeWidth={2.2} />
            <span>新建项目</span>
          </button>
        </div>
      ) : (
        /* Project Cards Gallery */
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((proj) => {
            const pct =
              proj.total_stages > 0
                ? Math.round((proj.completed_stages / proj.total_stages) * 100)
                : 0;
            const isRunning = proj.active_job_status === "running";
            const isQueued = proj.active_job_status === "queued";
            const isDone = proj.has_final_video && proj.stale_stages.length === 0 && !isRunning;

            return (
              <div
                key={proj.project_id}
                role="button"
                tabIndex={0}
                onClick={() => onOpenProject(proj.project_id)}
                onKeyDown={(e) => e.key === "Enter" && onOpenProject(proj.project_id)}
                className="apple-card apple-card-interactive group flex cursor-pointer flex-col overflow-hidden rounded-[18px] text-left outline-none"
              >
                {/* 16:9 Thumbnail Cover */}
                <div className="relative aspect-video w-full overflow-hidden bg-[#141519]">
                  {proj.thumbnail_url ? (
                    <img
                      src={proj.thumbnail_url}
                      alt={proj.title}
                      loading="lazy"
                      className="h-full w-full object-cover transition duration-500 group-hover:scale-[1.03]"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-zinc-600">
                      <Film className="h-9 w-9 opacity-50" strokeWidth={1.4} />
                    </div>
                  )}

                  {/* Top-left Solution & Source Pill */}
                  <div className="absolute top-3 left-3 flex items-center gap-1.5">
                    <span className="rounded-full bg-black/58 px-2.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-md">
                      {solutionLabel(proj.solution)}
                    </span>
                    {proj.source_type === "remote" && (
                      <span className="flex items-center gap-1 rounded-full bg-black/58 px-2 py-0.5 text-[11px] text-white/90 backdrop-blur-md">
                        <Globe className="h-3 w-3" />
                      </span>
                    )}
                  </div>

                  {/* Top-right Quick Hover Actions */}
                  <div className="absolute top-3 right-3 flex items-center gap-1 opacity-0 transition group-hover:opacity-100">
                    <button
                      type="button"
                      onClick={(e) => handleReveal(e, proj.dir_path)}
                      title="在 Finder 中打开目录"
                      className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-black/62 text-white backdrop-blur-md transition hover:bg-black/80"
                    >
                      <FolderOpen className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      disabled={deletingId === proj.project_id}
                      onClick={(e) => void handleDelete(e, proj)}
                      title="删除项目"
                      className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-black/62 text-white backdrop-blur-md transition hover:bg-red-600/90"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {/* Bottom-right Duration + Resolution */}
                  {proj.duration_sec != null && (
                    <div className="tabular-nums absolute right-3 bottom-2.5 rounded-md bg-black/65 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur-md">
                      {proj.width && proj.height ? `${proj.width}×${proj.height} · ` : ""}
                      {formatDurationCompact(proj.duration_sec)}
                    </div>
                  )}
                </div>

                {/* Card Body */}
                <div className="flex flex-1 flex-col justify-between p-4">
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="line-clamp-1 text-[15px] font-semibold tracking-tight">
                        {proj.title}
                      </h3>
                      <span
                        className="shrink-0 text-[11.5px]"
                        style={{ color: "var(--text-tertiary)" }}
                      >
                        {categoryLabel(proj.category)}
                      </span>
                    </div>

                    {/* Status Line */}
                    <div className="mt-2 flex items-center gap-2 text-[12px]">
                      {isRunning ? (
                        <span
                          className="inline-flex items-center gap-1.5 font-medium"
                          style={{ color: "var(--accent)" }}
                        >
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          <span>处理中 · {proj.active_job_stage ?? "准备中"}</span>
                        </span>
                      ) : isQueued ? (
                        <span
                          className="inline-flex items-center gap-1.5 font-medium"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          <Clock className="h-3.5 w-3.5" />
                          <span>排队等待执行</span>
                        </span>
                      ) : isDone ? (
                        <span
                          className="inline-flex items-center gap-1 font-medium"
                          style={{ color: "var(--success)" }}
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          <span>成片就绪</span>
                        </span>
                      ) : proj.dirty_dub_count > 0 ? (
                        <span className="font-medium" style={{ color: "var(--warning)" }}>
                          {proj.dirty_dub_count} 句译文待重配
                        </span>
                      ) : (
                        <span style={{ color: "var(--text-secondary)" }}>
                          已完成 {proj.completed_stages} / {proj.total_stages} 阶段
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Thin Progress Bar + Footer Stats */}
                  <div className="mt-4 space-y-2.5">
                    <div
                      className="h-1 w-full overflow-hidden rounded-full"
                      style={{ background: "var(--bg-subtle)" }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${Math.max(isRunning ? 10 : 0, pct)}%`,
                          background: isDone ? "var(--success)" : "var(--accent)",
                        }}
                      />
                    </div>

                    <div
                      className="tabular-nums flex items-center justify-between text-[11.5px]"
                      style={{ color: "var(--text-tertiary)" }}
                    >
                      <span>
                        耗时 {formatDurationCompact(proj.total_elapsed_sec)} ·{" "}
                        {formatCostCny(proj.estimated_cost_cny)}
                      </span>
                      <span>{formatRelativeTime(proj.updated_at)}</span>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </main>
  );
}
