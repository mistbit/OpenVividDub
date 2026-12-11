import type { JobRecord, ProjectSummary, SystemInfo } from "../api/types";

export function isProjectDone(proj: ProjectSummary): boolean {
  return (
    proj.has_final_video &&
    proj.stale_stages.length === 0 &&
    proj.active_job_status !== "running" &&
    proj.active_job_status !== "queued"
  );
}

export function isProjectNeedsAttention(proj: ProjectSummary): boolean {
  const isRunning = proj.active_job_status === "running";
  const isQueued = proj.active_job_status === "queued";
  const hasFailed = proj.stages.some((s) => s.status === "failed");
  return (
    !isRunning &&
    !isQueued &&
    (hasFailed || proj.dirty_dub_count > 0 || (proj.has_final_video && proj.stale_stages.length > 0))
  );
}

export function getProjectProgress(proj: ProjectSummary) {
  const pct =
    proj.total_stages > 0 ? Math.round((proj.completed_stages / proj.total_stages) * 100) : 0;
  const isRunning = proj.active_job_status === "running";
  const isQueued = proj.active_job_status === "queued";
  const isDone = isProjectDone(proj);
  const hasFailed = proj.stages.some((s) => s.status === "failed");
  const needsAttention = isProjectNeedsAttention(proj);
  const barWidth = Math.max(isRunning ? 10 : 0, pct);

  const barClass = hasFailed
    ? "bg-[#FA2D55]"
    : isDone
      ? "bg-[#34C759]"
      : needsAttention
        ? "bg-[#FF9500]"
        : "bg-[#007AFF]";

  return { pct, isRunning, isQueued, isDone, hasFailed, needsAttention, barWidth, barClass };
}

export interface DailyActivityPoint {
  dateKey: string;
  dayLabel: string;
  updatedCount: number;
  createdCount: number;
  videoMinutes: number;
}

export interface StudioOverviewStats {
  totalProjects: number;
  doneProjects: number;
  activeProjects: number;
  attentionProjects: number;
  runningProjects: number;
  queuedProjects: number;
  deliveryRatePct: number;
  stageCompletionPct: number;
  envReadinessPct: number;
  allReadinessPct: number;
  totalCostCny: number;
  totalElapsedSec: number;
  totalDurationSec: number;
  solutionCounts: {
    full: number;
    dub: number;
    sub: number;
  };
  weeklyTrends: DailyActivityPoint[];
  prioritizedProjects: ProjectSummary[];
}

function toLocalDateKey(date: Date): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function computeStudioOverviewStats(
  projects: ProjectSummary[],
  jobs: JobRecord[],
  systemInfo?: SystemInfo,
): StudioOverviewStats {
  const totalProjects = projects.length;
  const doneProjects = projects.filter(isProjectDone).length;
  const activeProjects = totalProjects - doneProjects;
  const attentionProjects = projects.filter(isProjectNeedsAttention).length;
  const runningProjects =
    jobs.filter((j) => j.status === "running").length ||
    projects.filter((p) => p.active_job_status === "running").length;
  const queuedProjects =
    jobs.filter((j) => j.status === "queued").length ||
    projects.filter((p) => p.active_job_status === "queued").length;

  const deliveryRatePct = totalProjects > 0 ? Math.round((doneProjects / totalProjects) * 100) : 0;

  let completedStagesSum = 0;
  let totalStagesSum = 0;
  let totalCostCny = 0;
  let totalElapsedSec = 0;
  let totalDurationSec = 0;
  const solutionCounts = { full: 0, dub: 0, sub: 0 };

  for (const p of projects) {
    completedStagesSum += p.completed_stages;
    totalStagesSum += p.total_stages;
    totalCostCny += p.estimated_cost_cny || 0;
    totalElapsedSec += p.total_elapsed_sec || 0;
    totalDurationSec += p.duration_sec || 0;
    if (p.solution === "full") solutionCounts.full += 1;
    else if (p.solution === "dub") solutionCounts.dub += 1;
    else if (p.solution === "sub") solutionCounts.sub += 1;
  }

  const stageCompletionPct =
    totalStagesSum > 0 ? Math.round((completedStagesSum / totalStagesSum) * 100) : 0;

  let envChecksPassed = 0;
  const envChecksTotal = 3;
  if (systemInfo) {
    if (systemInfo.ffmpeg_ready) envChecksPassed += 1;
    if (systemInfo.llm_configured) envChecksPassed += 1;
    if (systemInfo.hf_token_configured) envChecksPassed += 1;
  }
  const envReadinessPct = systemInfo ? Math.round((envChecksPassed / envChecksTotal) * 100) : 0;

  const allReadinessPct =
    totalProjects > 0
      ? Math.round((deliveryRatePct + stageCompletionPct + envReadinessPct) / 3)
      : envReadinessPct;

  // Build 7-day rolling activity series ending today
  const dayBuckets = new Map<string, DailyActivityPoint>();
  const orderedKeys: string[] = [];
  const today = new Date();
  today.setHours(0, 0, 0, 0);

  for (let offset = 6; offset >= 0; offset--) {
    const d = new Date(today);
    d.setDate(today.getDate() - offset);
    const key = toLocalDateKey(d);
    const dayLabel = offset === 0 ? "今天" : `${d.getMonth() + 1}/${d.getDate()}`;
    orderedKeys.push(key);
    dayBuckets.set(key, {
      dateKey: key,
      dayLabel,
      updatedCount: 0,
      createdCount: 0,
      videoMinutes: 0,
    });
  }

  for (const p of projects) {
    const updTs = Date.parse(p.updated_at);
    if (!Number.isNaN(updTs)) {
      const updKey = toLocalDateKey(new Date(updTs));
      const b = dayBuckets.get(updKey);
      if (b) {
        b.updatedCount += 1;
        b.videoMinutes += Math.round(((p.duration_sec || 0) / 60) * 10) / 10;
      }
    }
    const crtTs = Date.parse(p.created_at);
    if (!Number.isNaN(crtTs)) {
      const crtKey = toLocalDateKey(new Date(crtTs));
      const b = dayBuckets.get(crtKey);
      if (b) {
        b.createdCount += 1;
      }
    }
  }

  const weeklyTrends = orderedKeys.map((k) => {
    const pt = dayBuckets.get(k)!;
    return {
      ...pt,
      videoMinutes: Math.round(pt.videoMinutes * 10) / 10,
    };
  });

  // Prioritize running -> queued -> attention -> most recently updated
  const prioritizedProjects = [...projects]
    .sort((a, b) => {
      const score = (p: ProjectSummary) => {
        if (p.active_job_status === "running") return 4;
        if (p.active_job_status === "queued") return 3;
        if (isProjectNeedsAttention(p)) return 2;
        if (!isProjectDone(p)) return 1;
        return 0;
      };
      const diff = score(b) - score(a);
      if (diff !== 0) return diff;
      return (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0);
    })
    .slice(0, 5);

  return {
    totalProjects,
    doneProjects,
    activeProjects,
    attentionProjects,
    runningProjects,
    queuedProjects,
    deliveryRatePct,
    stageCompletionPct,
    envReadinessPct,
    allReadinessPct,
    totalCostCny,
    totalElapsedSec,
    totalDurationSec,
    solutionCounts,
    weeklyTrends,
    prioritizedProjects,
  };
}
