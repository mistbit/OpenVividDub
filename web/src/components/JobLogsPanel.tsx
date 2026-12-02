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

  return (
    <div className="space-y-4">
      {/* Live Job Card */}
      <div className="apple-card rounded-2xl p-4">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4" style={{ color: "var(--accent)" }} />
              <span className="text-[14px] font-semibold">
                {latestJob ? jobKindLabel(latestJob.kind) : "最近任务日志"}
              </span>
              {latestJob && (
                <span
                  className="rounded-full px-2 py-0.5 text-[11px] font-medium"
                  style={{
                    background:
                      latestJob.status === "running"
                        ? "var(--accent-soft)"
                        : latestJob.status === "completed"
                          ? "var(--success-soft)"
                          : latestJob.status === "failed"
                            ? "var(--danger-soft)"
                            : "var(--bg-subtle)",
                    color:
                      latestJob.status === "running"
                        ? "var(--accent)"
                        : latestJob.status === "completed"
                          ? "var(--success)"
                          : latestJob.status === "failed"
                            ? "var(--danger)"
                            : "var(--text-secondary)",
                  }}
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
            <p className="mt-1 text-[12.5px]" style={{ color: "var(--text-secondary)" }}>
              {latestJob ? latestJob.message : "本次会话尚无运行记录（已有阶段产物均已加载）"}
            </p>
          </div>

          {latestJob && (latestJob.status === "running" || latestJob.status === "queued") && (
            <button
              type="button"
              onClick={() => void onCancelJob(latestJob.job_id)}
              className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[12px] font-medium"
              style={{ background: "var(--danger-soft)", color: "var(--danger)" }}
            >
              <Square className="h-3 w-3 fill-current" />
              <span>停止任务</span>
            </button>
          )}
        </div>

        {latestJob && latestJob.status === "running" && (
          <div className="mt-3">
            <div className="mb-1 flex justify-between text-[11.5px] tabular-nums">
              <span style={{ color: "var(--text-tertiary)" }}>
                当前阶段：{latestJob.current_stage ?? "准备中"}
              </span>
              <span style={{ color: "var(--accent)" }}>
                {Math.round(latestJob.progress * 100)}%
              </span>
            </div>
            <div
              className="h-1.5 w-full overflow-hidden rounded-full"
              style={{ background: "var(--bg-subtle)" }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${Math.max(4, Math.round(latestJob.progress * 100))}%`,
                  background: "var(--accent)",
                }}
              />
            </div>
          </div>
        )}

        {latestJob && latestJob.logs.length > 0 && (
          <div
            className="mt-3.5 max-h-[280px] overflow-y-auto rounded-xl p-3 font-mono text-[11.5px] leading-relaxed"
            style={{
              background: "#121316",
              color: "#d4d4d8",
            }}
          >
            {latestJob.logs.map((ln, idx) => (
              <div key={idx} className="break-all whitespace-pre-wrap">
                {ln}
              </div>
            ))}
            <div ref={logEndRef} />
          </div>
        )}
      </div>

      {/* Stage Artifacts Overview */}
      <div className="apple-card rounded-2xl p-4">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-[14px] font-semibold">各阶段本地产物</span>
          <button
            type="button"
            onClick={() => onRevealPath(projectDir)}
            className="flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1 text-[12px] font-medium transition"
            style={{ background: "var(--bg-subtle)", color: "var(--text-primary)" }}
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>打开项目目录</span>
          </button>
        </div>

        <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
          {stages.map((st) => (
            <div key={st.stage_id} className="flex items-center justify-between gap-3 py-2.5 text-[12.5px]">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="font-medium">{st.label}</span>
                  <span
                    className="font-mono text-[11px]"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    {st.stage_id}
                  </span>
                </div>
                {st.summary && (
                  <div className="mt-0.5 text-[11.5px]" style={{ color: "var(--text-secondary)" }}>
                    {st.summary}
                  </div>
                )}
              </div>

              <div className="flex shrink-0 items-center gap-2.5">
                {st.elapsed_sec != null && (
                  <span
                    className="tabular-nums text-[11.5px]"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    {formatDurationCompact(st.elapsed_sec)}
                  </span>
                )}
                {st.artifact_paths[0] && (
                  <button
                    type="button"
                    onClick={() => onRevealPath(st.artifact_paths[0])}
                    className="cursor-pointer rounded-full px-2.5 py-0.5 text-[11.5px] font-medium transition"
                    style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
                  >
                    定位文件
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
