import {
  Activity,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  Film,
  FolderOpen,
  Languages,
  Mic,
  Plus,
  Sparkles,
  Subtitles,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { JobRecord, ProjectSummary, SystemInfo } from "../api/types";
import { PageHeader } from "../components/shared/PageHeader";
import {
  formatCostCny,
  formatDurationCompact,
  formatRelativeTime,
  languagePairBadge,
  solutionLabel,
} from "../utils/format";
import {
  computeStudioOverviewStats,
  getProjectProgress,
  isProjectDone,
  isProjectNeedsAttention,
} from "../utils/projectMetrics";
import type { ProjectFilterMode, TabKey } from "../utils/routes";

interface OverviewPageProps {
  projects: ProjectSummary[];
  jobs: JobRecord[];
  systemInfo?: SystemInfo;
  loading: boolean;
  onOpenProject: (projectId: string) => void;
  onNavigate: (tab: TabKey, filter?: ProjectFilterMode) => void;
  onOpenNewProject: () => void;
  onRevealWorkDir: () => void;
}

type TrendMetric = "updatedCount" | "createdCount" | "videoMinutes";

function OverviewSkeleton() {
  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <div className="h-7 w-48 rounded-xl apple-skeleton" />
        <div className="h-3.5 w-80 rounded-lg apple-skeleton" />
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="apple-card rounded-2xl p-5 space-y-3">
            <div className="h-3.5 w-24 rounded-md apple-skeleton" />
            <div className="h-8 w-16 rounded-lg apple-skeleton" />
            <div className="h-3 w-28 rounded-md apple-skeleton" />
          </div>
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 apple-card rounded-2xl p-6 h-60 apple-skeleton" />
        <div className="lg:col-span-7 apple-card rounded-2xl p-6 h-60 apple-skeleton" />
      </div>
    </div>
  );
}

function ThreeRingsSvg({
  deliveryPct,
  stagePct,
  envPct,
  overallPct,
}: {
  deliveryPct: number;
  stagePct: number;
  envPct: number;
  overallPct: number;
}) {
  const rings = [
    { r: 58, pct: deliveryPct, color: "#34C759", track: "rgba(52, 199, 89, 0.14)" },
    { r: 46, pct: stagePct, color: "#007AFF", track: "rgba(0, 122, 255, 0.14)" },
    { r: 34, pct: envPct, color: "#5856D6", track: "rgba(88, 86, 214, 0.14)" },
  ];

  return (
    <div className="relative w-[138px] h-[138px] shrink-0 flex items-center justify-center">
      <svg width="138" height="138" viewBox="0 0 138 138" className="-rotate-90" aria-hidden="true">
        {rings.map((ring, idx) => {
          const c = 2 * Math.PI * ring.r;
          const clamped = Math.max(0, Math.min(100, ring.pct));
          const offset = c * (1 - clamped / 100);
          return (
            <g key={idx}>
              <circle
                cx="69"
                cy="69"
                r={ring.r}
                fill="none"
                stroke={ring.track}
                strokeWidth="8"
              />
              <circle
                cx="69"
                cy="69"
                r={ring.r}
                fill="none"
                stroke={ring.color}
                strokeWidth="8"
                strokeLinecap="round"
                strokeDasharray={c}
                strokeDashoffset={offset}
                className="transition-all duration-500"
              />
            </g>
          );
        })}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center pointer-events-none">
        <span className="text-base font-bold tabular-nums text-[#1D1D1F] dark:text-white leading-none">
          {overallPct}%
        </span>
        <span className="text-[10px] text-[#6E6E73] dark:text-[#AEAEB2] mt-1">综合就绪</span>
      </div>
    </div>
  );
}

export function OverviewPage({
  projects,
  jobs,
  systemInfo,
  loading,
  onOpenProject,
  onNavigate,
  onOpenNewProject,
  onRevealWorkDir,
}: OverviewPageProps) {
  const [trendMetric, setTrendMetric] = useState<TrendMetric>("updatedCount");

  const stats = useMemo(
    () => computeStudioOverviewStats(projects, jobs, systemInfo),
    [projects, jobs, systemInfo],
  );

  if (loading && projects.length === 0) {
    return <OverviewSkeleton />;
  }

  const maxTrendVal = Math.max(
    1,
    ...stats.weeklyTrends.map((d) => {
      if (trendMetric === "updatedCount") return d.updatedCount;
      if (trendMetric === "createdCount") return d.createdCount;
      return d.videoMinutes;
    }),
  );

  const trendSummary = stats.weeklyTrends.reduce(
    (acc, cur) => {
      acc.updated += cur.updatedCount;
      acc.created += cur.createdCount;
      acc.minutes += cur.videoMinutes;
      return acc;
    },
    { updated: 0, created: 0, minutes: 0 },
  );

  const totalBySolution = Math.max(1, stats.totalProjects);
  const fullPct = Math.round((stats.solutionCounts.full / totalBySolution) * 100);
  const dubPct = Math.round((stats.solutionCounts.dub / totalBySolution) * 100);
  const subPct = Math.round((stats.solutionCounts.sub / totalBySolution) * 100);

  return (
    <div className="space-y-6 apple-fade">
      <PageHeader
        title="工作室概览"
        description="本地视频本地化产出规模、近 7 日制作活跃度、流水线推进与本地算力状态"
        actions={
          <button
            type="button"
            onClick={onOpenNewProject}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#007AFF] hover:bg-[#0062CC] text-white text-xs font-semibold shadow-xs transition cursor-pointer active:scale-[0.98]"
          >
            <Plus className="w-3.5 h-3.5" strokeWidth={2.4} />
            <span>新建项目</span>
          </button>
        }
      />

      {/* Row 1: 4 Focused Operational KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <button
          type="button"
          onClick={() => onNavigate("projects", "all")}
          className="apple-card rounded-2xl p-5 text-left cursor-pointer hover:border-[#007AFF]/40 transition space-y-2"
        >
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>项目总数</span>
            <Film className="w-4 h-4 text-[#007AFF]" />
          </div>
          <div className="text-3xl font-bold tabular-nums text-[#1D1D1F] dark:text-white">
            {stats.totalProjects}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] truncate">
            <span className="text-[#248A3D] dark:text-[#34C759] font-semibold">
              已成片 {stats.doneProjects} 项
            </span>{" "}
            · 进行中 {stats.activeProjects} 项
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("queue")}
          className="apple-card rounded-2xl p-5 text-left cursor-pointer hover:border-[#FA2D55]/40 transition space-y-2"
        >
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>本地算力状态</span>
            <Activity className="w-4 h-4 text-[#FA2D55]" />
          </div>
          <div
            className={`text-3xl font-bold tabular-nums ${
              stats.runningProjects > 0
                ? "text-[#007AFF] dark:text-[#409CFF]"
                : "text-[#1D1D1F] dark:text-white"
            }`}
          >
            {stats.runningProjects > 0 ? `运行 ${stats.runningProjects}` : "空闲"}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] truncate">
            排队 {stats.queuedProjects} 项 · 累计耗时 {formatDurationCompact(stats.totalElapsedSec)}
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("projects", "done")}
          className="apple-card rounded-2xl p-5 text-left cursor-pointer hover:border-[#34C759]/40 transition space-y-2"
        >
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>成片交付率</span>
            <CheckCircle2 className="w-4 h-4 text-[#34C759]" />
          </div>
          <div className="text-3xl font-bold tabular-nums text-[#248A3D] dark:text-[#34C759]">
            {stats.deliveryRatePct}%
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] truncate">
            阶段推进 {stats.stageCompletionPct}% · 待关注 {stats.attentionProjects} 项
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("projects", "all")}
          className="apple-card rounded-2xl p-5 text-left cursor-pointer hover:border-[#FF9500]/40 transition space-y-2"
        >
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>翻译估算费用</span>
            <Sparkles className="w-4 h-4 text-[#FF9500]" />
          </div>
          <div className="text-3xl font-bold tabular-nums text-[#1D1D1F] dark:text-white">
            {formatCostCny(stats.totalCostCny)}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] truncate">
            视频总时长 {formatDurationCompact(stats.totalDurationSec)} · 其余环节全本地免费
          </div>
        </button>
      </div>

      {/* Row 2: Three Rings + 7-Day Activity Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Concentric Telemetry + Scheme Breakdown */}
        <div className="lg:col-span-5 apple-card rounded-2xl p-6 flex flex-col justify-between gap-5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white">
                生产进度与方案分布
              </h2>
              <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5">
                汇总成片交付、阶段完成度及本地化方案类型占比
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759] shrink-0">
              环境 {stats.envReadinessPct}%
            </span>
          </div>

          <div className="flex flex-col sm:flex-row items-center gap-6">
            <ThreeRingsSvg
              deliveryPct={stats.deliveryRatePct}
              stagePct={stats.stageCompletionPct}
              envPct={stats.envReadinessPct}
              overallPct={stats.allReadinessPct}
            />

            <div className="flex-1 w-full space-y-3.5 text-xs">
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <span className="flex items-center gap-1.5 font-medium text-[#1D1D1F] dark:text-[#E5E5EA]">
                    <Languages className="w-3.5 h-3.5 text-[#34C759]" />
                    全本地化方案 ({stats.solutionCounts.full})
                  </span>
                  <span className="font-bold text-[#248A3D] dark:text-[#34C759] tabular-nums">
                    {fullPct}%
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E] overflow-hidden">
                  <div
                    className="h-full bg-[#34C759] rounded-full transition-all duration-500"
                    style={{ width: `${Math.min(100, fullPct)}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <span className="flex items-center gap-1.5 font-medium text-[#1D1D1F] dark:text-[#E5E5EA]">
                    <Mic className="w-3.5 h-3.5 text-[#007AFF]" />
                    仅克隆配音 ({stats.solutionCounts.dub})
                  </span>
                  <span className="font-bold text-[#007AFF] dark:text-[#409CFF] tabular-nums">
                    {dubPct}%
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E] overflow-hidden">
                  <div
                    className="h-full bg-[#007AFF] rounded-full transition-all duration-500"
                    style={{ width: `${Math.min(100, dubPct)}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <span className="flex items-center gap-1.5 font-medium text-[#1D1D1F] dark:text-[#E5E5EA]">
                    <Subtitles className="w-3.5 h-3.5 text-[#5856D6]" />
                    仅字幕翻译 ({stats.solutionCounts.sub})
                  </span>
                  <span className="font-bold text-[#5856D6] dark:text-[#7D7AFF] tabular-nums">
                    {subPct}%
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E] overflow-hidden">
                  <div
                    className="h-full bg-[#5856D6] rounded-full transition-all duration-500"
                    style={{ width: `${Math.min(100, subPct)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 7-Day Activity Chart */}
        <div className="lg:col-span-7 apple-card rounded-2xl p-6 flex flex-col justify-between gap-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white">
                近 7 日工作区活跃度
              </h2>
              <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5">
                {trendMetric === "updatedCount" && `7 日累计更新项目 ${trendSummary.updated} 次`}
                {trendMetric === "createdCount" && `7 日新建项目 ${trendSummary.created} 个`}
                {trendMetric === "videoMinutes" &&
                  `7 日活跃项目时长 ${trendSummary.minutes.toFixed(1)} 分钟`}
              </p>
            </div>

            <div className="apple-segmented-track flex text-xs">
              {(
                [
                  ["updatedCount", "更新项目"],
                  ["createdCount", "新建项目"],
                  ["videoMinutes", "视频分钟"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setTrendMetric(key)}
                  className={`px-3 py-1 transition cursor-pointer ${
                    trendMetric === key
                      ? "apple-seg-active"
                      : "text-[#6E6E73] dark:text-[#AEAEB2] font-medium hover:text-[#1D1D1F] dark:hover:text-white"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-7 gap-2.5 pt-2 items-end h-40">
            {stats.weeklyTrends.map((d) => {
              const val =
                trendMetric === "updatedCount"
                  ? d.updatedCount
                  : trendMetric === "createdCount"
                    ? d.createdCount
                    : d.videoMinutes;
              const pct = Math.max(6, Math.round((val / maxTrendVal) * 100));
              const barColor =
                trendMetric === "updatedCount"
                  ? "bg-[#007AFF]"
                  : trendMetric === "createdCount"
                    ? "bg-[#34C759]"
                    : "bg-[#FF9500]";
              const isToday = d.dayLabel === "今天";

              return (
                <div
                  key={d.dateKey}
                  className="flex flex-col items-center justify-end h-full gap-1.5 group"
                  title={`${d.dateKey}: 更新 ${d.updatedCount} · 新建 ${d.createdCount} · ${d.videoMinutes.toFixed(1)} 分钟`}
                >
                  <span className="text-[11px] font-bold tabular-nums text-[#1D1D1F] dark:text-white">
                    {trendMetric === "videoMinutes" && val > 0 ? val.toFixed(1) : val}
                  </span>
                  <div className="w-full max-w-[36px] flex-1 bg-[#F5F5F7] dark:bg-[#1C1C1E] rounded-xl flex items-end overflow-hidden p-0.5">
                    <div
                      className={`w-full rounded-[9px] transition-all duration-300 ${barColor} ${
                        val === 0
                          ? "opacity-20"
                          : isToday
                            ? "opacity-100"
                            : "opacity-75 group-hover:opacity-100"
                      }`}
                      style={{ height: `${val === 0 ? 6 : pct}%` }}
                    />
                  </div>
                  <span
                    className={`text-[11px] font-medium ${
                      isToday
                        ? "text-[#007AFF] dark:text-[#409CFF] font-semibold"
                        : "text-[#6E6E73] dark:text-[#AEAEB2]"
                    }`}
                  >
                    {d.dayLabel}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Row 3: Prioritized Recent Projects + Engine Readiness Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Recent / Attention Projects */}
        <div className="apple-card rounded-2xl p-6 flex flex-col justify-between gap-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white flex items-center gap-2">
                <Film className="w-4 h-4 text-[#007AFF]" />
                <span>待关注与近期项目</span>
              </h2>
              <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5">
                优先展示运行中、待重配或最近编辑的本地化项目，点击直达工作台
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("projects", "all")}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF] hover:opacity-85 transition cursor-pointer shrink-0"
            >
              <span>全部 ({stats.totalProjects})</span>
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {stats.prioritizedProjects.length === 0 ? (
            <div className="apple-subcard rounded-xl py-8 text-center space-y-3">
              <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
                暂无本地化视频项目，点击右上角创建第一个项目
              </p>
              <button
                type="button"
                onClick={onOpenNewProject}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-[#007AFF] text-white text-xs font-semibold cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>新建项目</span>
              </button>
            </div>
          ) : (
            <div className="space-y-2">
              {stats.prioritizedProjects.map((p, idx) => {
                const { pct } = getProjectProgress(p);
                const done = isProjectDone(p);
                const attention = isProjectNeedsAttention(p);
                const isRunning = p.active_job_status === "running";
                const fillClass = isRunning
                  ? "bg-[#007AFF]/10 dark:bg-[#007AFF]/20"
                  : done
                    ? "bg-[#34C759]/10 dark:bg-[#34C759]/15"
                    : attention
                      ? "bg-[#FF9500]/10 dark:bg-[#FF9500]/15"
                      : "bg-[#007AFF]/8 dark:bg-[#007AFF]/12";

                return (
                  <button
                    key={p.project_id}
                    type="button"
                    onClick={() => onOpenProject(p.project_id)}
                    className="apple-subcard w-full text-left rounded-xl px-3.5 py-2.5 relative overflow-hidden cursor-pointer hover:border-[#007AFF]/35 transition group"
                  >
                    <div
                      className={`absolute inset-y-0 left-0 transition-all ${fillClass}`}
                      style={{ width: `${Math.max(8, pct)}%` }}
                    />
                    <div className="relative flex items-center justify-between gap-3 text-xs">
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className="w-5 h-5 rounded-md bg-white dark:bg-[#2C2C2E] text-[#1D1D1F] dark:text-white font-bold text-[11px] flex items-center justify-center shadow-2xs shrink-0">
                          {idx + 1}
                        </span>
                        <span className="font-semibold text-[#1D1D1F] dark:text-white truncate group-hover:text-[#007AFF] dark:group-hover:text-[#409CFF] transition">
                          {p.title}
                        </span>
                        <span className="px-1.5 py-0.5 rounded-full bg-white/80 dark:bg-[#2C2C2E] text-[#6E6E73] dark:text-[#AEAEB2] text-[10px] font-semibold shrink-0">
                          {solutionLabel(p.solution)} · {languagePairBadge(p.source_lang, p.target_lang)}
                        </span>
                      </div>
                      <div className="flex items-center gap-2.5 shrink-0 tabular-nums">
                        <span
                          className={`text-[11px] font-semibold ${
                            isRunning
                              ? "text-[#007AFF] dark:text-[#409CFF]"
                              : done
                                ? "text-[#248A3D] dark:text-[#34C759]"
                                : attention
                                  ? "text-[#B25000] dark:text-[#FFB340]"
                                  : "text-[#6E6E73] dark:text-[#AEAEB2]"
                          }`}
                        >
                          {isRunning
                            ? "运行中"
                            : done
                              ? "成片就绪"
                              : attention
                                ? "待处理"
                                : `${p.completed_stages}/${p.total_stages}`}
                        </span>
                        <span className="text-[11px] text-[#86868B]">
                          {formatRelativeTime(p.updated_at)}
                        </span>
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Engine Readiness Summary Card */}
        <div className="apple-card rounded-2xl p-6 flex flex-col justify-between gap-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white flex items-center gap-2">
                <Cpu className="w-4 h-4 text-[#5856D6] dark:text-[#7D7AFF]" />
                <span>本地引擎就绪概览</span>
              </h2>
              <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5">
                本机 Apple Silicon 推理栈、媒体转码及翻译网关连接状态
              </p>
            </div>
            <span
              className={`px-2.5 py-1 rounded-full text-xs font-semibold shrink-0 ${
                systemInfo?.ffmpeg_ready && systemInfo?.llm_configured
                  ? "bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759]"
                  : "bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]"
              }`}
            >
              {systemInfo?.ffmpeg_ready && systemInfo?.llm_configured ? "核心链路就绪" : "待检查配置"}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="apple-subcard p-4 rounded-xl space-y-1">
              <div className="text-[#6E6E73] dark:text-[#AEAEB2] font-medium">FFmpeg 媒体引擎</div>
              <div
                className={`text-lg font-bold ${
                  systemInfo?.ffmpeg_ready
                    ? "text-[#248A3D] dark:text-[#34C759]"
                    : "text-[#FA2D55]"
                }`}
              >
                {systemInfo ? (systemInfo.ffmpeg_ready ? "已就绪" : "未检测到") : "检测中…"}
              </div>
              <div className="text-[11px] text-[#6E6E73] dark:text-[#AEAEB2] truncate">
                音视频抽离、混音与压制
              </div>
            </div>

            <div className="apple-subcard p-4 rounded-xl space-y-1">
              <div className="text-[#6E6E73] dark:text-[#AEAEB2] font-medium">LLM 翻译 API</div>
              <div
                className={`text-lg font-bold ${
                  systemInfo?.llm_configured
                    ? "text-[#007AFF] dark:text-[#409CFF]"
                    : "text-[#B25000] dark:text-[#FFB340]"
                }`}
              >
                {systemInfo ? (systemInfo.llm_configured ? "已配置密钥" : "未配置密钥") : "检测中…"}
              </div>
              <div className="text-[11px] text-[#6E6E73] dark:text-[#AEAEB2] font-mono truncate">
                {systemInfo?.defaults.translate_model || "deepseek-chat"}
              </div>
            </div>

            <div className="apple-subcard p-4 rounded-xl space-y-1">
              <div className="text-[#6E6E73] dark:text-[#AEAEB2] font-medium">语音识别与分离</div>
              <div className="text-lg font-bold text-[#1D1D1F] dark:text-white truncate">
                {systemInfo?.defaults.asr || "mlx_whisper"}
              </div>
              <div className="text-[11px] text-[#6E6E73] dark:text-[#AEAEB2] truncate">
                分离：{systemInfo?.defaults.separator || "demucs"}
              </div>
            </div>

            <div className="apple-subcard p-4 rounded-xl space-y-1">
              <div className="text-[#6E6E73] dark:text-[#AEAEB2] font-medium">音色克隆引擎</div>
              <div className="text-lg font-bold text-[#5856D6] dark:text-[#7D7AFF] truncate">
                {systemInfo?.defaults.dub || "qwen3_mlx"}
              </div>
              <div className="text-[11px] text-[#6E6E73] dark:text-[#AEAEB2] truncate">
                HF Token：{systemInfo?.hf_token_configured ? "已配置" : "未配置"}
              </div>
            </div>
          </div>

          <div className="pt-2 border-t border-black/[0.05] dark:border-white/[0.07] flex items-center justify-between text-xs">
            <button
              type="button"
              onClick={() => onNavigate("system")}
              className="inline-flex items-center gap-1 font-semibold text-[#007AFF] dark:text-[#409CFF] hover:underline cursor-pointer"
            >
              <span>查看完整引擎矩阵</span>
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={onRevealWorkDir}
              disabled={!systemInfo?.work_dir}
              className="inline-flex items-center gap-1 font-medium text-[#6E6E73] dark:text-[#AEAEB2] hover:text-[#1D1D1F] dark:hover:text-white cursor-pointer disabled:opacity-40"
            >
              <FolderOpen className="w-3.5 h-3.5" />
              <span>打开工作目录</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
