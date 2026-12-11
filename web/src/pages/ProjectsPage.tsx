import {
  AlertCircle,
  ArrowUpDown,
  CheckCircle2,
  Clock,
  Film,
  FolderOpen,
  Globe,
  LayoutGrid,
  LayoutList,
  Loader2,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { ProjectSummary } from "../api/types";
import { ConfirmModal } from "../components/shared/ConfirmModal";
import { PageHeader } from "../components/shared/PageHeader";
import { Pagination } from "../components/shared/Pagination";
import { SegmentedControl } from "../components/SegmentedControl";
import { useAppStore } from "../store/useAppStore";
import {
  categoryLabel,
  formatCostCny,
  formatDateTime,
  formatDurationCompact,
  formatRelativeTime,
  languageLabel,
  languagePairBadge,
  solutionLabel,
  stageLabel,
} from "../utils/format";
import { getProjectProgress, isProjectDone } from "../utils/projectMetrics";
import type { ProjectFilterMode } from "../utils/routes";

interface ProjectsPageProps {
  projects: ProjectSummary[];
  loading: boolean;
  initialFilter?: ProjectFilterMode;
  onOpenProject: (projectId: string) => void;
  onOpenNewProject: () => void;
  onDeleted: () => void;
}

type ViewMode = "list" | "grid";
type SortMode = "updated_desc" | "created_desc" | "duration_desc" | "elapsed_desc" | "title_asc";

const VIEW_STORAGE_KEY = "ovd-projects-view";
const LIST_PAGE_SIZE_KEY = "ovd-projects-page-size-list";
const GRID_PAGE_SIZE_KEY = "ovd-projects-page-size-grid";

const LIST_PAGE_SIZE_OPTIONS = [10, 20, 50];
const GRID_PAGE_SIZE_OPTIONS = [6, 12, 24];

function readInitialViewMode(): ViewMode {
  try {
    const saved = localStorage.getItem(VIEW_STORAGE_KEY);
    if (saved === "list" || saved === "grid") return saved;
  } catch {
    // ignore storage failures
  }
  return "list";
}

function readInitialPageSize(key: string, options: number[], fallback: number): number {
  try {
    const raw = Number(localStorage.getItem(key));
    if (options.includes(raw)) return raw;
  } catch {
    // ignore storage failures
  }
  return fallback;
}

function ProjectStatusBadge({ proj }: { proj: ProjectSummary }) {
  const { isRunning, isQueued, isDone, hasFailed } = getProjectProgress(proj);

  if (isRunning) {
    return (
      <span className="inline-flex min-w-0 items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]">
        <Loader2 className="h-3 w-3 shrink-0 animate-spin" />
        <span className="truncate">处理中 · {stageLabel(proj.active_job_stage)}</span>
      </span>
    );
  }
  if (isQueued) {
    return (
      <span className="inline-flex min-w-0 items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]">
        <Clock className="h-3 w-3 shrink-0" />
        <span className="truncate">排队等待执行</span>
      </span>
    );
  }
  if (hasFailed) {
    return (
      <span className="inline-flex min-w-0 items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A]">
        <AlertCircle className="h-3 w-3 shrink-0" />
        <span className="truncate">存在异常阶段</span>
      </span>
    );
  }
  if (isDone) {
    return (
      <span className="inline-flex min-w-0 items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759]">
        <CheckCircle2 className="h-3 w-3 shrink-0" />
        <span className="truncate">成片就绪</span>
      </span>
    );
  }
  if (proj.dirty_dub_count > 0) {
    return (
      <span className="inline-flex min-w-0 items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]">
        <AlertCircle className="h-3 w-3 shrink-0" />
        <span className="truncate">{proj.dirty_dub_count} 句译文待重配</span>
      </span>
    );
  }
  if (proj.has_final_video && proj.stale_stages.length > 0) {
    return (
      <span className="inline-flex min-w-0 items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]">
        <AlertCircle className="h-3 w-3 shrink-0" />
        <span className="truncate">配置已变更 · 待重渲染</span>
      </span>
    );
  }
  return (
    <span className="inline-flex min-w-0 items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]">
      <span className="truncate">
        已完成 {proj.completed_stages} / {proj.total_stages} 阶段
      </span>
    </span>
  );
}

export function ProjectsPage({
  projects,
  loading,
  initialFilter,
  onOpenProject,
  onOpenNewProject,
  onDeleted,
}: ProjectsPageProps) {
  const pushToast = useAppStore((s) => s.pushToast);
  const listTopRef = useRef<HTMLDivElement>(null);

  const [filter, setFilter] = useState<ProjectFilterMode>(initialFilter || "all");
  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortMode>("updated_desc");
  const [viewMode, setViewMode] = useState<ViewMode>(readInitialViewMode);
  const [listPageSize, setListPageSize] = useState<number>(() =>
    readInitialPageSize(LIST_PAGE_SIZE_KEY, LIST_PAGE_SIZE_OPTIONS, 10),
  );
  const [gridPageSize, setGridPageSize] = useState<number>(() =>
    readInitialPageSize(GRID_PAGE_SIZE_KEY, GRID_PAGE_SIZE_OPTIONS, 12),
  );
  const [page, setPage] = useState(1);
  const [confirmDeleteProj, setConfirmDeleteProj] = useState<ProjectSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    if (initialFilter) {
      setFilter(initialFilter);
      setPage(1);
    }
  }, [initialFilter]);

  const pageSize = viewMode === "list" ? listPageSize : gridPageSize;
  const pageSizeOptions = viewMode === "list" ? LIST_PAGE_SIZE_OPTIONS : GRID_PAGE_SIZE_OPTIONS;

  const counts = useMemo(() => {
    const done = projects.filter(isProjectDone).length;
    return {
      all: projects.length,
      active: projects.length - done,
      done,
    };
  }, [projects]);

  const filteredAndSorted = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = projects.filter((p) => {
      if (filter === "done" && !isProjectDone(p)) return false;
      if (filter === "active" && isProjectDone(p)) return false;
      if (!q) return true;
      return (
        p.title.toLowerCase().includes(q) ||
        p.project_id.toLowerCase().includes(q) ||
        p.source_uri.toLowerCase().includes(q) ||
        solutionLabel(p.solution).toLowerCase().includes(q) ||
        categoryLabel(p.category).toLowerCase().includes(q) ||
        `${p.source_lang} ${p.target_lang} ${languagePairBadge(p.source_lang, p.target_lang)} ${languageLabel(p.source_lang)} ${languageLabel(p.target_lang)}`
          .toLowerCase()
          .includes(q)
      );
    });

    const sorted = [...list];
    sorted.sort((a, b) => {
      switch (sortBy) {
        case "created_desc":
          return (Date.parse(b.created_at) || 0) - (Date.parse(a.created_at) || 0);
        case "duration_desc":
          return (b.duration_sec ?? -1) - (a.duration_sec ?? -1);
        case "elapsed_desc":
          return b.total_elapsed_sec - a.total_elapsed_sec;
        case "title_asc":
          return a.title.localeCompare(b.title, "zh-CN");
        default:
          return (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0);
      }
    });
    return sorted;
  }, [projects, filter, query, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filteredAndSorted.length / pageSize));
  const safePage = Math.min(page, totalPages);

  useEffect(() => {
    if (page !== safePage) {
      setPage(safePage);
    }
  }, [page, safePage]);

  const paginated = useMemo(() => {
    const start = (safePage - 1) * pageSize;
    return filteredAndSorted.slice(start, start + pageSize);
  }, [filteredAndSorted, safePage, pageSize]);

  const handleViewModeChange = (next: ViewMode) => {
    setViewMode(next);
    setPage(1);
    try {
      localStorage.setItem(VIEW_STORAGE_KEY, next);
    } catch {
      // ignore
    }
  };

  const handleFilterChange = (next: ProjectFilterMode) => {
    setFilter(next);
    setPage(1);
  };

  const handleQueryChange = (val: string) => {
    setQuery(val);
    setPage(1);
  };

  const handleSortChange = (next: SortMode) => {
    setSortBy(next);
    setPage(1);
  };

  const handlePageSizeChange = (nextSize: number) => {
    if (viewMode === "list") {
      setListPageSize(nextSize);
      try {
        localStorage.setItem(LIST_PAGE_SIZE_KEY, String(nextSize));
      } catch {
        // ignore
      }
    } else {
      setGridPageSize(nextSize);
      try {
        localStorage.setItem(GRID_PAGE_SIZE_KEY, String(nextSize));
      } catch {
        // ignore
      }
    }
    setPage(1);
  };

  const handlePageChange = (nextPage: number) => {
    const clamped = Math.min(Math.max(1, nextPage), totalPages);
    setPage(clamped);
    listTopRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const handleConfirmDelete = async () => {
    if (!confirmDeleteProj) return;
    setDeleting(true);
    try {
      await api.deleteProject(confirmDeleteProj.project_id);
      pushToast(`已删除「${confirmDeleteProj.title}」`, "info");
      setConfirmDeleteProj(null);
      onDeleted();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "删除失败", "error");
    } finally {
      setDeleting(false);
    }
  };

  const handleReveal = (e: React.MouseEvent, dirPath: string) => {
    e.stopPropagation();
    void api.revealPath(dirPath);
  };

  const hasSearch = query.trim().length > 0;

  return (
    <div className="space-y-5 apple-fade">
      <PageHeader
        title="全部项目"
        description={`共 ${projects.length} 个本地化项目，支持筛选、排序及列表/卡片视图，点击项目进入工作室`}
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

      {/* Search & Filter Toolbar */}
      <div
        ref={listTopRef}
        className="apple-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 scroll-mt-4"
      >
        <div className="relative w-full sm:w-72">
          <Search className="w-3.5 h-3.5 text-[#86868B] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => handleQueryChange(e.target.value)}
            placeholder="按项目名称、语种或 ID 过滤..."
            aria-label="搜索项目"
            className="apple-input w-full pl-8 pr-8 py-1.5 rounded-xl text-xs outline-none focus:ring-2 focus:ring-[#007AFF]/30 placeholder-[#86868B]"
          />
          {hasSearch && (
            <button
              type="button"
              onClick={() => handleQueryChange("")}
              aria-label="清除搜索"
              className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 rounded-full text-[#86868B] hover:text-[#1D1D1F] dark:hover:text-white cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <SegmentedControl
            size="sm"
            value={filter}
            onChange={handleFilterChange}
            options={[
              { value: "all", label: "全部", badge: counts.all },
              { value: "active", label: "进行中", badge: counts.active },
              { value: "done", label: "已完成", badge: counts.done },
            ]}
          />

          <div
            className="apple-input inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs"
            title="排序方式"
          >
            <ArrowUpDown className="w-3.5 h-3.5 text-[#86868B] shrink-0" />
            <select
              aria-label="排序方式"
              value={sortBy}
              onChange={(e) => handleSortChange(e.target.value as SortMode)}
              className="bg-transparent font-semibold text-[#1D1D1F] dark:text-white outline-none cursor-pointer pr-1"
            >
              <option value="updated_desc">最近更新</option>
              <option value="created_desc">最新创建</option>
              <option value="duration_desc">视频时长</option>
              <option value="elapsed_desc">处理耗时</option>
              <option value="title_asc">名称 A-Z</option>
            </select>
          </div>

          <SegmentedControl
            size="sm"
            value={viewMode}
            onChange={handleViewModeChange}
            options={[
              {
                value: "list",
                label: "列表",
                icon: <LayoutList className="w-3.5 h-3.5" />,
              },
              {
                value: "grid",
                label: "卡片",
                icon: <LayoutGrid className="w-3.5 h-3.5" />,
              },
            ]}
          />
        </div>
      </div>

      {/* Loading Skeleton */}
      {loading && projects.length === 0 ? (
        viewMode === "list" ? (
          <div className="apple-card overflow-hidden rounded-2xl">
            {[1, 2, 3, 4, 5].map((n, idx) => (
              <div
                key={n}
                className={`flex items-center gap-4 px-5 py-3.5 ${
                  idx > 0 ? "border-t border-black/[0.04] dark:border-white/[0.05]" : ""
                }`}
              >
                <div className="h-[54px] w-[96px] shrink-0 rounded-xl apple-skeleton" />
                <div className="flex-1 space-y-2">
                  <div className="h-4 w-52 rounded-md apple-skeleton" />
                  <div className="h-3 w-32 rounded-md apple-skeleton" />
                </div>
                <div className="hidden h-4 w-28 rounded-md md:block apple-skeleton" />
              </div>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {[1, 2, 3].map((n) => (
              <div key={n} className="apple-card h-[290px] rounded-2xl apple-skeleton" />
            ))}
          </div>
        )
      ) : filteredAndSorted.length === 0 ? (
        /* Clean Empty State */
        <div className="apple-card flex flex-col items-center justify-center rounded-2xl px-6 py-20 text-center">
          <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-[#EAF4FF] dark:bg-[#007AFF]/15 text-[#007AFF] dark:text-[#409CFF]">
            {hasSearch ? <Search className="h-6 w-6" /> : <Sparkles className="h-6 w-6" />}
          </div>
          <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white">
            {projects.length === 0
              ? "开始你的第一个出海视频项目"
              : hasSearch
                ? "未找到匹配的项目"
                : "当前分组暂无项目"}
          </h2>
          <p className="mt-1.5 max-w-md text-xs leading-relaxed text-[#6E6E73] dark:text-[#AEAEB2]">
            {hasSearch
              ? `没有与「${query.trim()}」匹配的项目，可尝试更换关键词或切换分组。`
              : "导入本机视频或直接粘贴 B 站 / YouTube 链接嗅探画质，自动完成分离、转写、翻译、音色克隆配音、硬字幕擦除与成片压制。"}
          </p>
          {hasSearch ? (
            <button
              type="button"
              onClick={() => handleQueryChange("")}
              className="mt-6 inline-flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-2 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition"
            >
              <X className="h-3.5 w-3.5" />
              <span>清除搜索条件</span>
            </button>
          ) : filter !== "all" && projects.length > 0 ? (
            <button
              type="button"
              onClick={() => handleFilterChange("all")}
              className="mt-6 inline-flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-2 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition"
            >
              <span>查看全部 {projects.length} 个项目</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onOpenNewProject}
              className="mt-6 inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#007AFF] hover:bg-[#0062CC] px-5 py-2.5 text-xs font-semibold text-white shadow-xs transition active:scale-[0.98]"
            >
              <Plus className="h-4 w-4" strokeWidth={2.2} />
              <span>新建项目</span>
            </button>
          )}
        </div>
      ) : (
        <>
          {viewMode === "list" ? (
            /* FitTogether Semantic Table View */
            <div className="apple-card rounded-2xl overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[13px]">
                  <thead className="apple-table-head text-xs">
                    <tr>
                      <th className="py-3.5 px-4 font-medium">项目名称 / 方案</th>
                      <th className="py-3.5 px-4 font-medium">视频规格</th>
                      <th className="py-3.5 px-4 font-medium">状态与进度</th>
                      <th className="py-3.5 px-4 font-medium">耗时 / 费用</th>
                      <th className="py-3.5 px-4 font-medium">更新时间</th>
                      <th className="py-3.5 px-4 font-medium text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.04] dark:divide-white/[0.05]">
                    {paginated.map((proj) => {
                      const { isRunning, barWidth, barClass } = getProjectProgress(proj);
                      const resolutionText =
                        proj.width && proj.height ? `${proj.width}×${proj.height}` : "—";

                      return (
                        <tr
                          key={proj.project_id}
                          className="hover:bg-black/[0.015] dark:hover:bg-white/[0.02] transition group"
                        >
                          <td className="py-3.5 px-4">
                            <div className="flex items-center gap-3.5 min-w-0">
                              <button
                                type="button"
                                onClick={() => onOpenProject(proj.project_id)}
                                className="relative h-[50px] w-[88px] shrink-0 overflow-hidden rounded-xl bg-[#141519] cursor-pointer"
                              >
                                {proj.thumbnail_url ? (
                                  <img
                                    src={proj.thumbnail_url}
                                    alt={proj.title}
                                    loading="lazy"
                                    className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.04]"
                                  />
                                ) : (
                                  <div className="flex h-full w-full items-center justify-center text-[#636366]">
                                    <Film className="h-5 w-5 opacity-70" strokeWidth={1.5} />
                                  </div>
                                )}
                                {isRunning && (
                                  <span className="absolute top-1.5 left-1.5 h-2 w-2 rounded-full bg-[#007AFF] ring-2 ring-black/40 animate-pulse" />
                                )}
                              </button>

                              <div className="min-w-0">
                                <div className="flex items-center gap-1.5">
                                  <button
                                    type="button"
                                    onClick={() => onOpenProject(proj.project_id)}
                                    className="truncate font-semibold text-[#1D1D1F] dark:text-white hover:text-[#007AFF] hover:underline cursor-pointer text-left max-w-[260px]"
                                  >
                                    {proj.title}
                                  </button>
                                  {proj.source_type === "remote" && (
                                    <span
                                      title="远程视频源"
                                      className="inline-flex shrink-0 items-center text-[#86868B]"
                                    >
                                      <Globe className="h-3.5 w-3.5" strokeWidth={1.8} />
                                    </span>
                                  )}
                                </div>

                                <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px]">
                                  <span className="rounded-md px-1.5 py-0.5 font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]">
                                    {solutionLabel(proj.solution)}
                                  </span>
                                  <span className="tabular-nums rounded-md px-1.5 py-0.5 font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]">
                                    {languagePairBadge(proj.source_lang, proj.target_lang)}
                                  </span>
                                  <span className="text-[#86868B] dark:text-[#8E8E93]">
                                    {categoryLabel(proj.category)}
                                  </span>
                                </div>
                              </div>
                            </div>
                          </td>

                          <td className="py-3.5 px-4 tabular-nums whitespace-nowrap">
                            <div className="font-semibold text-[#1D1D1F] dark:text-white">
                              {formatDurationCompact(proj.duration_sec)}
                            </div>
                            <div className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
                              {resolutionText}
                            </div>
                          </td>

                          <td className="py-3.5 px-4 min-w-[180px]">
                            <div className="flex items-center justify-between gap-2">
                              <ProjectStatusBadge proj={proj} />
                              {proj.total_stages > 0 && (
                                <span className="tabular-nums text-[11px] font-semibold text-[#86868B]">
                                  {proj.completed_stages}/{proj.total_stages}
                                </span>
                              )}
                            </div>
                            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E]">
                              <div
                                className={`h-full rounded-full transition-all duration-300 ${barClass}`}
                                style={{ width: `${barWidth}%` }}
                              />
                            </div>
                          </td>

                          <td className="py-3.5 px-4 tabular-nums whitespace-nowrap">
                            <div className="text-xs font-medium text-[#1D1D1F] dark:text-[#E5E5EA]">
                              {formatDurationCompact(proj.total_elapsed_sec)}
                            </div>
                            <div className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
                              {formatCostCny(proj.estimated_cost_cny)}
                            </div>
                          </td>

                          <td
                            className="py-3.5 px-4 tabular-nums text-xs text-[#6E6E73] dark:text-[#AEAEB2] whitespace-nowrap"
                            title={formatDateTime(proj.updated_at)}
                          >
                            {formatRelativeTime(proj.updated_at)}
                          </td>

                          <td className="py-3.5 px-4 text-right whitespace-nowrap space-x-1.5">
                            <button
                              type="button"
                              onClick={() => onOpenProject(proj.project_id)}
                              className="px-3 py-1 rounded-full text-xs font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF] hover:opacity-85 transition cursor-pointer"
                            >
                              工作台
                            </button>
                            <button
                              type="button"
                              onClick={(e) => handleReveal(e, proj.dir_path)}
                              title="在 Finder 中打开目录"
                              aria-label="在 Finder 中打开目录"
                              className="inline-flex h-7 w-7 items-center justify-center rounded-lg text-[#6E6E73] dark:text-[#AEAEB2] hover:bg-black/[0.05] dark:hover:bg-white/[0.08] hover:text-[#1D1D1F] dark:hover:text-white transition cursor-pointer align-middle"
                            >
                              <FolderOpen className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setConfirmDeleteProj(proj);
                              }}
                              title="删除项目"
                              aria-label="删除项目"
                              className="inline-flex h-7 w-7 items-center justify-center rounded-lg text-[#6E6E73] dark:text-[#AEAEB2] hover:bg-[#FFEBF0] dark:hover:bg-[#FA2D55]/15 hover:text-[#FA2D55] transition cursor-pointer align-middle"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <Pagination
                embedded
                total={filteredAndSorted.length}
                page={safePage}
                pageSize={pageSize}
                pageSizeOptions={pageSizeOptions}
                onPageChange={handlePageChange}
                onPageSizeChange={handlePageSizeChange}
                noun="个项目"
              />
            </div>
          ) : (
            /* Project Cards Gallery */
            <>
              <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
                {paginated.map((proj) => {
                  const { barWidth, barClass } = getProjectProgress(proj);

                  return (
                    <div
                      key={proj.project_id}
                      role="button"
                      tabIndex={0}
                      onClick={() => onOpenProject(proj.project_id)}
                      onKeyDown={(e) => {
                        if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) {
                          e.preventDefault();
                          onOpenProject(proj.project_id);
                        }
                      }}
                      className="apple-card group flex cursor-pointer flex-col overflow-hidden rounded-2xl text-left outline-none hover:border-[#007AFF]/40 transition"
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
                          <div className="flex h-full w-full items-center justify-center text-[#636366]">
                            <Film className="h-9 w-9 opacity-60" strokeWidth={1.4} />
                          </div>
                        )}

                        {/* Top-left Solution & Source Pill */}
                        <div className="absolute top-3 left-3 flex items-center gap-1.5">
                          <span className="rounded-full bg-black/60 px-2.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-md">
                            {solutionLabel(proj.solution)}
                          </span>
                          <span className="tabular-nums rounded-full bg-black/60 px-2 py-0.5 text-[11px] font-medium text-white/95 backdrop-blur-md">
                            {languagePairBadge(proj.source_lang, proj.target_lang)}
                          </span>
                          {proj.source_type === "remote" && (
                            <span
                              title="远程视频源"
                              className="flex items-center gap-1 rounded-full bg-black/60 px-2 py-0.5 text-[11px] text-white/90 backdrop-blur-md"
                            >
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
                            aria-label="在 Finder 中打开目录"
                            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-black/65 text-white backdrop-blur-md transition hover:bg-black/85"
                          >
                            <FolderOpen className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setConfirmDeleteProj(proj);
                            }}
                            title="删除项目"
                            aria-label="删除项目"
                            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-black/65 text-white backdrop-blur-md transition hover:bg-[#FA2D55]"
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
                            <h3 className="line-clamp-1 text-sm font-bold text-[#1D1D1F] dark:text-white">
                              {proj.title}
                            </h3>
                            <span className="shrink-0 text-[11px] text-[#86868B] dark:text-[#8E8E93]">
                              {categoryLabel(proj.category)}
                            </span>
                          </div>

                          <div className="mt-2 flex items-center gap-2">
                            <ProjectStatusBadge proj={proj} />
                          </div>
                        </div>

                        <div className="mt-4 space-y-2.5">
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#F5F5F7] dark:bg-[#1C1C1E]">
                            <div
                              className={`h-full rounded-full transition-all duration-300 ${barClass}`}
                              style={{ width: `${barWidth}%` }}
                            />
                          </div>

                          <div className="tabular-nums flex items-center justify-between text-[11px] text-[#6E6E73] dark:text-[#AEAEB2]">
                            <span>
                              耗时 {formatDurationCompact(proj.total_elapsed_sec)} ·{" "}
                              {formatCostCny(proj.estimated_cost_cny)}
                            </span>
                            <span title={formatDateTime(proj.updated_at)}>
                              {formatRelativeTime(proj.updated_at)}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              <Pagination
                embedded={false}
                total={filteredAndSorted.length}
                page={safePage}
                pageSize={pageSize}
                pageSizeOptions={pageSizeOptions}
                onPageChange={handlePageChange}
                onPageSizeChange={handlePageSizeChange}
                noun="个项目"
              />
            </>
          )}
        </>
      )}

      <ConfirmModal
        open={Boolean(confirmDeleteProj)}
        title="删除本地化项目"
        description={
          confirmDeleteProj
            ? `确定删除项目「${confirmDeleteProj.title}」及其工作目录吗？此操作不可撤销。`
            : ""
        }
        confirmLabel="确认删除"
        destructive
        busy={deleting}
        onCancel={() => setConfirmDeleteProj(null)}
        onConfirm={() => void handleConfirmDelete()}
      />
    </div>
  );
}
