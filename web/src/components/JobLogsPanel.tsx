import { FolderOpen, Square, Terminal } from "lucide-react";
import { useEffect, useRef } from "react";
import type { JobRecord, StageStatus } from "../api/types";
import { formatDurationCompact, jobKindLabel } from "../utils/format";

interface JobLogsPanelProps {
  projectDir: string;
  stages: StageStatus[];
  projectJobs: JobRecord[];
  onCancelJob: (jobId: string) => Promise<void>;
  onRevealPath: (path: string) => void;
}

function stageBadge(status: StageStatus["status"]) {
  switch (status) {
    case "completed":
      return {
        label: "已完成",
        className: "bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759]",
      };
    case "running":
      return {
        label: "运行中",
        className: "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]",
      };
    case "stale":
      return {
        label: "待更新",
        className: "bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]",
      };
    case "failed":
      return {
        label: "失败",
        className: "bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A]",
      };
    case "skipped":
      return {
        label: "已跳过",
        className: "bg-black/[0.05] dark:bg-white/[0.08] text-[#86868B] dark:text-[#8E8E93]",
      };
    default:
      return {
        label: "未执行",
        className: "bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]",
      };
  }
}

export function JobLogsPanel({
  projectDir,
  stages,
  projectJobs,
  onCancelJob,
  onRevealPath,
}: JobLogsPanelProps) {
  const latestJob = projectJobs[0] ?? null;
  const logEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [latestJob?.logs.length]);

  const jobBadgeClass = (status: JobRecord["status"]) => {
    if (status === "running") {
      return "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]";
    }
    if (status === "completed") {
      return "bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759]";
    }
    if (status === "failed") {
      return "bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A]";
    }
    return "bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]";
  };

  return (
    <div className="space-y-4">
      {/* Live Job Card */}
      <div className="apple-card rounded-2xl p-5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-[#007AFF]" />
              <span className="text-sm font-bold text-[#1D1D1F] dark:text-white">
                {latestJob ? jobKindLabel(latestJob.kind) : "最近任务日志"}
              </span>
              {latestJob && (
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${jobBadgeClass(
                    latestJob.status,
                  )}`}
                >
                  {latestJob.status === "running"
                    ? "运行中"
                    : latestJob.status === "queued"
                      ? "排队中"
                      : latestJob.status === "completed"
                        ? "已完成"
                        : latestJob.status === "failed"
                          ? "失败"
                          : "已取消"}
                </span>
              )}
            </div>
            <p className="mt-1 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
              {latestJob ? latestJob.message : "本次会话尚无运行记录（已有阶段产物均已加载）"}
            </p>
          </div>

          {latestJob && (latestJob.status === "running" || latestJob.status === "queued") && (
            <button
              type="button"
              onClick={() => void onCancelJob(latestJob.job_id)}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A] hover:opacity-85 transition"
            >
              <Square className="h-3 w-3 fill-current" />
              <span>停止任务</span>
            </button>
          )}
        </div>

        {latestJob && latestJob.status === "running" && (
          <div className="mt-3.5">
            <div className="mb-1.5 flex justify-between text-xs tabular-nums">
              <span className="text-[#6E6E73] dark:text-[#AEAEB2]">
                当前阶段：{latestJob.current_stage ?? "准备中"}
              </span>
              <span className="font-bold text-[#007AFF] dark:text-[#409CFF]">
                {Math.round(latestJob.progress * 100)}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E]">
              <div
                className="h-full rounded-full bg-[#007AFF] transition-all duration-300"
                style={{ width: `${Math.max(4, Math.round(latestJob.progress * 100))}%` }}
              />
            </div>
          </div>
        )}

        {latestJob && latestJob.logs.length > 0 && (
          <div className="mt-4 max-h-[280px] overflow-y-auto rounded-xl bg-[#141416] p-3.5 font-mono text-[11.5px] leading-relaxed text-[#E5E5EA] border border-black/[0.08] dark:border-white/[0.08]">
            {latestJob.logs.map((ln, idx) => (
              <div key={idx} className="break-all whitespace-pre-wrap">
                {ln}
              </div>
            ))}
            <div ref={logEndRef} />
          </div>
        )}
      </div>

      {/* Stage Artifacts Table Card */}
      <div className="apple-card rounded-2xl overflow-hidden">
        <div className="px-5 py-3.5 flex items-center justify-between border-b border-black/[0.05] dark:border-white/[0.06]">
          <span className="text-sm font-bold text-[#1D1D1F] dark:text-white">各阶段本地产物</span>
          <button
            type="button"
            onClick={() => onRevealPath(projectDir)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>打开项目目录</span>
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px]">
            <thead className="apple-table-head text-xs">
              <tr>
                <th className="py-3 px-4 font-medium">阶段</th>
                <th className="py-3 px-4 font-medium">状态</th>
                <th className="py-3 px-4 font-medium">耗时</th>
                <th className="py-3 px-4 font-medium text-right">产物</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-black/[0.04] dark:divide-white/[0.05]">
              {stages.map((st) => {
                const badge = stageBadge(st.status);
                return (
                  <tr
                    key={st.stage_id}
                    className="hover:bg-black/[0.015] dark:hover:bg-white/[0.02] transition"
                  >
                    <td className="py-3 px-4">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-[#1D1D1F] dark:text-white">
                          {st.label}
                        </span>
                        <span className="font-mono text-[11px] text-[#86868B] dark:text-[#8E8E93]">
                          {st.stage_id}
                        </span>
                      </div>
                      {st.summary && (
                        <div className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
                          {st.summary}
                        </div>
                      )}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span
                        className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${badge.className}`}
                      >
                        {badge.label}
                      </span>
                    </td>
                    <td className="py-3 px-4 tabular-nums text-xs text-[#6E6E73] dark:text-[#AEAEB2] whitespace-nowrap">
                      {formatDurationCompact(st.elapsed_sec)}
                    </td>
                    <td className="py-3 px-4 text-right whitespace-nowrap">
                      {st.artifact_paths[0] ? (
                        <button
                          type="button"
                          onClick={() => onRevealPath(st.artifact_paths[0])}
                          className="cursor-pointer rounded-full px-3 py-1 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition"
                        >
                          定位文件
                        </button>
                      ) : (
                        <span className="text-xs text-[#86868B]">—</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
