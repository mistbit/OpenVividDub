import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Clock,
  Layers,
  Loader2,
  Search,
  Square,
  Terminal,
  X,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { JobRecord } from "../api/types";
import { PageHeader } from "../components/shared/PageHeader";
import { SlideOverDrawer } from "../components/shared/SlideOverDrawer";
import { formatRelativeTime, jobKindLabel, stageLabel } from "../utils/format";

interface QueuePageProps {
  jobs: JobRecord[];
  onOpenProject: (projectId: string) => void;
  onCancelJob: (jobId: string) => Promise<void>;
}

type JobFilter = "all" | "active" | "completed" | "failed";

function jobStatusBadge(status: JobRecord["status"]) {
  switch (status) {
    case "running":
      return {
        label: "运行中",
        className: "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]",
        dotClass: "bg-[#007AFF] animate-pulse",
      };
    case "queued":
      return {
        label: "排队中",
        className: "bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]",
        dotClass: "bg-[#FF9500]",
      };
    case "completed":
      return {
        label: "已完成",
        className: "bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759]",
        dotClass: "bg-[#34C759]",
      };
    case "failed":
      return {
        label: "失败",
        className: "bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A]",
        dotClass: "bg-[#FA2D55]",
      };
    default:
      return {
        label: "已取消",
        className: "bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]",
        dotClass: "bg-[#8E8E93]",
      };
  }
}

export function QueuePage({ jobs, onOpenProject, onCancelJob }: QueuePageProps) {
  const [filter, setFilter] = useState<JobFilter>("all");
  const [query, setQuery] = useState("");
  const [inspectedJobId, setInspectedJobId] = useState<string | null>(null);

  const counts = useMemo(() => {
    const running = jobs.filter((j) => j.status === "running").length;
    const queued = jobs.filter((j) => j.status === "queued").length;
    const completed = jobs.filter((j) => j.status === "completed").length;
    const failed = jobs.filter((j) => j.status === "failed" || j.status === "cancelled").length;
    return {
      all: jobs.length,
      running,
      queued,
      active: running + queued,
      completed,
      failed,
    };
  }, [jobs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return jobs.filter((j) => {
      if (filter === "active" && j.status !== "running" && j.status !== "queued") return false;
      if (filter === "completed" && j.status !== "completed") return false;
      if (filter === "failed" && j.status !== "failed" && j.status !== "cancelled") return false;
      if (!q) return true;
      return (
        j.project_title.toLowerCase().includes(q) ||
        j.project_id.toLowerCase().includes(q) ||
        j.message.toLowerCase().includes(q) ||
        jobKindLabel(j.kind).toLowerCase().includes(q)
      );
    });
  }, [jobs, filter, query]);

  const inspectedJob = useMemo(
    () => (inspectedJobId ? jobs.find((j) => j.job_id === inspectedJobId) ?? null : null),
    [jobs, inspectedJobId],
  );

  return (
    <div className="space-y-5 apple-fade">
      <PageHeader
        title="算力任务队列"
        description="单机串行调度保护 Apple Silicon 统一内存，实时追踪本地流水线任务、进度与终端日志"
      />

      {/* 4 Summary KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="apple-card rounded-2xl p-5 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>正在运行</span>
            <Activity className="w-4 h-4 text-[#007AFF]" />
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#007AFF] dark:text-[#409CFF]">
            {counts.running}
          </div>
        </div>

        <div className="apple-card rounded-2xl p-5 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>排队等待</span>
            <Clock className="w-4 h-4 text-[#FF9500]" />
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#B25000] dark:text-[#FFB340]">
            {counts.queued}
          </div>
        </div>

        <div className="apple-card rounded-2xl p-5 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>已完成</span>
            <CheckCircle2 className="w-4 h-4 text-[#34C759]" />
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#248A3D] dark:text-[#34C759]">
            {counts.completed}
          </div>
        </div>

        <div className="apple-card rounded-2xl p-5 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>失败 / 已取消</span>
            <AlertCircle className="w-4 h-4 text-[#FA2D55]" />
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#1D1D1F] dark:text-white">
            {counts.failed}
          </div>
        </div>
      </div>

      {/* Filter & Search Toolbar */}
      <div className="apple-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="apple-segmented-track flex flex-wrap text-xs">
          {(
            [
              ["all", `全部 (${counts.all})`],
              ["active", `进行中 (${counts.active})`],
              ["completed", `已完成 (${counts.completed})`],
              ["failed", `异常/取消 (${counts.failed})`],
            ] as const
          ).map(([val, label]) => (
            <button
              key={val}
              type="button"
              onClick={() => setFilter(val)}
              className={`px-3.5 py-1.5 transition cursor-pointer ${
                filter === val
                  ? "apple-seg-active"
                  : "text-[#6E6E73] dark:text-[#AEAEB2] font-medium hover:text-[#1D1D1F] dark:hover:text-white"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="w-3.5 h-3.5 text-[#86868B] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索项目或任务状态..."
            className="apple-input w-full pl-8 pr-8 py-1.5 rounded-xl text-xs outline-none focus:ring-2 focus:ring-[#007AFF]/30 placeholder-[#86868B]"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 rounded-full text-[#86868B] hover:text-[#1D1D1F] dark:hover:text-white cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Jobs Table */}
      <div className="apple-card rounded-2xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px]">
            <thead className="apple-table-head text-xs">
              <tr>
                <th className="py-3.5 px-4 font-medium">项目 / 任务类型</th>
                <th className="py-3.5 px-4 font-medium">当前状态</th>
                <th className="py-3.5 px-4 font-medium">执行进度</th>
                <th className="py-3.5 px-4 font-medium">创建时间</th>
                <th className="py-3.5 px-4 font-medium text-right">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-black/[0.04] dark:divide-white/[0.05]">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-14 text-center text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
                    <div className="flex flex-col items-center gap-2">
                      <Layers className="w-6 h-6 opacity-40" />
                      <span>暂无匹配的算力任务记录</span>
                    </div>
                  </td>
                </tr>
              ) : (
                filtered.map((job) => {
                  const badge = jobStatusBadge(job.status);
                  const isLive = job.status === "running" || job.status === "queued";
                  const pct = Math.round(job.progress * 100);

                  return (
                    <tr
                      key={job.job_id}
                      className="hover:bg-black/[0.015] dark:hover:bg-white/[0.02] transition"
                    >
                      <td className="py-3.5 px-4 max-w-[320px]">
                        <button
                          type="button"
                          onClick={() => onOpenProject(job.project_id)}
                          className="font-semibold text-[#1D1D1F] dark:text-white hover:text-[#007AFF] hover:underline cursor-pointer text-left truncate block max-w-full"
                        >
                          {job.project_title}
                        </button>
                        <div className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2] truncate">
                          {jobKindLabel(job.kind)} · {job.message}
                        </div>
                      </td>

                      <td className="py-3.5 px-4 whitespace-nowrap">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${badge.className}`}
                        >
                          <span className={`w-1.5 h-1.5 rounded-full ${badge.dotClass}`} />
                          {badge.label}
                        </span>
                        {job.current_stage && (
                          <div className="mt-1 text-[11px] text-[#86868B]">
                            {stageLabel(job.current_stage)}
                          </div>
                        )}
                      </td>

                      <td className="py-3.5 px-4 min-w-[160px]">
                        <div className="flex items-center gap-2">
                          <div className="flex-1 h-1.5 rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E] overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all duration-300 ${
                                job.status === "completed"
                                  ? "bg-[#34C759]"
                                  : job.status === "failed"
                                    ? "bg-[#FA2D55]"
                                    : "bg-[#007AFF]"
                              }`}
                              style={{
                                width: `${
                                  job.status === "completed" ? 100 : Math.max(isLive ? 6 : 0, pct)
                                }%`,
                              }}
                            />
                          </div>
                          <span className="tabular-nums text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2] w-9 text-right">
                            {job.status === "completed" ? "100%" : `${pct}%`}
                          </span>
                        </div>
                      </td>

                      <td className="py-3.5 px-4 text-xs text-[#6E6E73] dark:text-[#AEAEB2] tabular-nums whitespace-nowrap">
                        {formatRelativeTime(job.created_at) || job.created_at}
                      </td>

                      <td className="py-3.5 px-4 text-right whitespace-nowrap space-x-1.5">
                        {isLive && (
                          <button
                            type="button"
                            onClick={() => void onCancelJob(job.job_id)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A] hover:opacity-85 transition cursor-pointer"
                          >
                            <Square className="w-3 h-3 fill-current" />
                            <span>停止</span>
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setInspectedJobId(job.job_id)}
                          className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition cursor-pointer"
                        >
                          <Terminal className="w-3 h-3" />
                          <span>日志</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => onOpenProject(job.project_id)}
                          className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF] hover:opacity-85 transition cursor-pointer"
                        >
                          <span>工作台</span>
                          <ArrowUpRight className="w-3 h-3" />
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Job Logs Slide-Over Drawer */}
      <SlideOverDrawer
        open={Boolean(inspectedJob)}
        onClose={() => setInspectedJobId(null)}
        maxWidthClass="max-w-2xl"
        title={inspectedJob ? `${inspectedJob.project_title} · 任务详情` : undefined}
        subtitle={
          inspectedJob
            ? `${jobKindLabel(inspectedJob.kind)} · ${inspectedJob.job_id}`
            : undefined
        }
        footerSlot={
          inspectedJob && (
            <div className="flex items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => {
                  onOpenProject(inspectedJob.project_id);
                  setInspectedJobId(null);
                }}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#007AFF] hover:bg-[#0062CC] text-white text-xs font-semibold cursor-pointer transition"
              >
                <span>进入项目工作台</span>
                <ArrowUpRight className="w-3.5 h-3.5" />
              </button>
              {(inspectedJob.status === "running" || inspectedJob.status === "queued") && (
                <button
                  type="button"
                  onClick={() => void onCancelJob(inspectedJob.job_id)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A] text-xs font-semibold cursor-pointer"
                >
                  <Square className="w-3 h-3 fill-current" />
                  <span>停止当前任务</span>
                </button>
              )}
            </div>
          )
        }
      >
        {inspectedJob && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
              <div className="apple-subcard rounded-xl p-3">
                <div className="text-[#6E6E73] dark:text-[#AEAEB2]">状态</div>
                <div className="mt-1 font-bold text-[#1D1D1F] dark:text-white flex items-center gap-1.5">
                  {inspectedJob.status === "running" && (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[#007AFF]" />
                  )}
                  {jobStatusBadge(inspectedJob.status).label}
                </div>
              </div>
              <div className="apple-subcard rounded-xl p-3">
                <div className="text-[#6E6E73] dark:text-[#AEAEB2]">当前阶段</div>
                <div className="mt-1 font-bold text-[#1D1D1F] dark:text-white">
                  {stageLabel(inspectedJob.current_stage)}
                </div>
              </div>
              <div className="apple-subcard rounded-xl p-3 col-span-2 sm:col-span-1">
                <div className="text-[#6E6E73] dark:text-[#AEAEB2]">进度</div>
                <div className="mt-1 font-bold tabular-nums text-[#007AFF] dark:text-[#409CFF]">
                  {inspectedJob.status === "completed"
                    ? "100%"
                    : `${Math.round(inspectedJob.progress * 100)}%`}
                </div>
              </div>
            </div>

            {inspectedJob.error && (
              <div className="rounded-xl p-3.5 bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/15 dark:text-[#FF453A] text-xs leading-relaxed">
                <div className="font-bold mb-1">错误信息</div>
                <div className="font-mono break-words">{inspectedJob.error}</div>
              </div>
            )}

            <div>
              <div className="text-xs font-bold text-[#1D1D1F] dark:text-white mb-2">
                实时终端日志 ({inspectedJob.logs.length} 行)
              </div>
              {inspectedJob.logs.length === 0 ? (
                <div className="apple-subcard rounded-xl py-8 text-center text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
                  暂无日志输出
                </div>
              ) : (
                <div className="max-h-[420px] overflow-y-auto rounded-xl bg-[#141416] p-3.5 font-mono text-[11.5px] leading-relaxed text-[#E5E5EA]">
                  {inspectedJob.logs.map((ln, idx) => (
                    <div key={idx} className="break-all whitespace-pre-wrap">
                      {ln}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </SlideOverDrawer>
    </div>
  );
}
