import {
  AlertCircle,
  ArrowUpDown,
  CheckCircle2,
  ChevronRight,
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
import type { ProjectSummary, SystemInfo } from "../api/types";
import { PaginationBar } from "../components/PaginationBar";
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

interface ProjectsPageProps {
  projects: ProjectSummary[];
  loading: boolean;
  systemInfo?: SystemInfo;
  onOpenProject: (projectId: string) => void;
  onOpenNewProject: () => void;
  onDeleted: () => void;
}

type ViewMode = "list" | "grid";
type FilterMode = "all" | "active" | "done";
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

function isProjectDone(proj: ProjectSummary): boolean {
  return (
    proj.has_final_video &&
    proj.stale_stages.length === 0 &&
    proj.active_job_status !== "running" &&
    proj.active_job_status !== "queued"
  );
}

function getProjectProgress(proj: ProjectSummary) {
  const pct =
    proj.total_stages > 0 ? Math.round((proj.completed_stages / proj.total_stages) * 100) : 0;
  const isRunning = proj.active_job_status === "running";
  const isQueued = proj.active_job_status === "queued";
  const isDone = isProjectDone(proj);
  const needsAttention = !isRunning && !isQueued && (proj.dirty_dub_count > 0 || (proj.has_final_video && proj.stale_stages.length > 0));
  const barWidth = Math.max(isRunning ? 10 : 0, pct);
  const barColor = isDone
    ? "var(--success)"
    : needsAttention
      ? "var(--warning)"
      : "var(--accent)";
  return { pct, isRunning, isQueued, isDone, needsAttention, barWidth, barColor };
}

function ProjectStatusBadge({ proj }: { proj: ProjectSummary }) {
  const { isRunning, isQueued, isDone } = getProjectProgress(proj);

  if (isRunning) {
    return (
      <span
        className="inline-flex min-w-0 items-center gap-1.5 font-medium"
        style={{ color: "var(--accent)" }}
      >
        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
        <span className="truncate">处理中 · {stageLabel(proj.active_job_stage)}</span>
      </span>
    );
  }
  if (isQueued) {
    return (
      <span
        className="inline-flex min-w-0 items-center gap-1.5 font-medium"
        style={{ color: "var(--text-secondary)" }}
      >
        <Clock className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">排队等待执行</span>
      </span>
    );
  }
  if (isDone) {
    return (
      <span
        className="inline-flex min-w-0 items-center gap-1 font-medium"
        style={{ color: "var(--success)" }}
      >
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">成片就绪</span>
      </span>
    );
  }
  if (proj.dirty_dub_count > 0) {
    return (
      <span
        className="inline-flex min-w-0 items-center gap-1 font-medium"
        style={{ color: "var(--warning)" }}
      >
        <AlertCircle className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">{proj.dirty_dub_count} 句译文待重配</span>
      </span>
    );
  }
  if (proj.has_final_video && proj.stale_stages.length > 0) {
    return (
      <span
        className="inline-flex min-w-0 items-center gap-1 font-medium"
        style={{ color: "var(--warning)" }}
      >
        <AlertCircle className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">配置已变更 · 待重渲染</span>
      </span>
    );
  }
  return (
    <span className="truncate" style={{ color: "var(--text-secondary)" }}>
      已完成 {proj.completed_stages} / {proj.total_stages} 阶段
    </span>
  );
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
  const listTopRef = useRef<HTMLDivElement>(null);

  const [filter, setFilter] = useState<FilterMode>("all");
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
  const [deletingId, setDeletingId] = useState<string | null>(null);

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

  const handleFilterChange = (next: FilterMode) => {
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
    if (window.scrollY > 120) {
      listTopRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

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

  const handleRowKeyDown = (e: React.KeyboardEvent<HTMLDivElement>, projectId: string) => {
    if (e.target !== e.currentTarget) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onOpenProject(projectId);
    }
  };

  const hasSearch = query.trim().length > 0;

  return (
    <main className="mx-auto w-full max-w-[1200px] px-6 py-8">
      {/* Minimal Apple-like Page Header */}
      <div className="mb-5">
        <h1 className="text-[26px] font-semibold tracking-tight sm:text-[28px]">
          视频本地化工作台
        </h1>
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

      {/* Workspace Control Toolbar */}
      <div
        ref={listTopRef}
        className="mb-5 flex scroll-mt-20 flex-col gap-3 lg:flex-row lg:items-center lg:justify-between"
      >
        <div className="flex items-center">
          <SegmentedControl
            value={filter}
            onChange={handleFilterChange}
            options={[
              { value: "all", label: "全部", badge: counts.all },
              { value: "active", label: "进行中", badge: counts.active },
              { value: "done", label: "已完成", badge: counts.done },
            ]}
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Search Input */}
          <div className="relative min-w-[180px] flex-1 sm:w-[220px] sm:flex-none">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2"
              style={{ color: "var(--text-tertiary)" }}
              strokeWidth={2}
            />
            <input
              type="text"
              value={query}
              onChange={(e) => handleQueryChange(e.target.value)}
              placeholder="搜索项目名称…"
              aria-label="搜索项目"
              className="apple-input h-9 w-full rounded-full pr-8 pl-8.5 text-[13px]"
            />
            {hasSearch && (
              <button
                type="button"
                onClick={() => handleQueryChange("")}
                aria-label="清除搜索"
                className="apple-icon-btn absolute top-1/2 right-1.5 flex h-6 w-6 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {/* Sort Selector */}
          <div
            className="apple-input relative flex h-9 items-center rounded-full pl-3 pr-2"
            title="排序方式"
          >
            <ArrowUpDown
              className="pointer-events-none mr-1.5 h-3.5 w-3.5 shrink-0"
              style={{ color: "var(--text-tertiary)" }}
              strokeWidth={1.9}
            />
            <select
              aria-label="排序方式"
              value={sortBy}
              onChange={(e) => handleSortChange(e.target.value as SortMode)}
              className="cursor-pointer bg-transparent pr-1 text-[12.5px] font-medium outline-none"
              style={{ color: "var(--text-primary)" }}
            >
              <option value="updated_desc">最近更新</option>
              <option value="created_desc">最新创建</option>
              <option value="duration_desc">视频时长</option>
              <option value="elapsed_desc">处理耗时</option>
              <option value="title_asc">名称 A-Z</option>
            </select>
          </div>

          {/* View Mode Switcher */}
          <SegmentedControl
            value={viewMode}
            onChange={handleViewModeChange}
            options={[
              {
                value: "list",
                label: "列表",
                icon: <LayoutList className="h-3.5 w-3.5" strokeWidth={1.9} />,
              },
              {
                value: "grid",
                label: "卡片",
                icon: <LayoutGrid className="h-3.5 w-3.5" strokeWidth={1.9} />,
              },
            ]}
          />
        </div>
      </div>

      {/* Loading Skeleton */}
      {loading && projects.length === 0 ? (
        viewMode === "list" ? (
          <div className="apple-card overflow-hidden rounded-[18px]">
            {[1, 2, 3, 4, 5].map((n, idx) => (
              <div
                key={n}
                className="flex animate-pulse items-center gap-4 px-5 py-3.5"
                style={{
                  borderTop: idx > 0 ? "1px solid var(--border-subtle)" : undefined,
                  opacity: 0.65,
                }}
              >
                <div
                  className="h-[54px] w-[96px] shrink-0 rounded-[10px]"
                  style={{ background: "var(--bg-subtle)" }}
                />
                <div className="flex-1 space-y-2">
                  <div
                    className="h-4 w-52 rounded-md"
                    style={{ background: "var(--bg-subtle)" }}
                  />
                  <div
                    className="h-3 w-32 rounded-md"
                    style={{ background: "var(--bg-subtle)" }}
                  />
                </div>
                <div
                  className="hidden h-4 w-28 rounded-md md:block"
                  style={{ background: "var(--bg-subtle)" }}
                />
              </div>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {[1, 2, 3].map((n) => (
              <div
                key={n}
                className="apple-card h-[290px] animate-pulse rounded-[18px]"
                style={{ opacity: 0.6 }}
              />
            ))}
          </div>
        )
      ) : filteredAndSorted.length === 0 ? (
        /* Clean Empty State */
        <div className="apple-card flex flex-col items-center justify-center rounded-[24px] px-6 py-20 text-center">
          <div
            className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl"
            style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
          >
            {hasSearch ? (
              <Search className="h-6 w-6" strokeWidth={1.8} />
            ) : (
              <Sparkles className="h-6 w-6" strokeWidth={1.8} />
            )}
          </div>
          <h2 className="text-[18px] font-semibold tracking-tight">
            {projects.length === 0
              ? "开始你的第一个出海视频项目"
              : hasSearch
                ? "未找到匹配的项目"
                : "当前分组暂无项目"}
          </h2>
          <p
            className="mt-1.5 max-w-md text-[13.5px] leading-relaxed"
            style={{ color: "var(--text-secondary)" }}
          >
            {hasSearch
              ? `没有与「${query.trim()}」匹配的项目，可尝试更换关键词或切换分组。`
              : "导入本机视频或直接粘贴 B 站链接嗅探画质，自动完成分离、转写、翻译、音色克隆配音、硬字幕擦除与成片压制。"}
          </p>
          {hasSearch ? (
            <button
              type="button"
              onClick={() => handleQueryChange("")}
              className="mt-6 flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-2 text-[13px] font-medium transition active:scale-[0.98]"
              style={{
                background: "var(--bg-subtle)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <X className="h-3.5 w-3.5" />
              <span>清除搜索条件</span>
            </button>
          ) : filter !== "all" && projects.length > 0 ? (
            <button
              type="button"
              onClick={() => handleFilterChange("all")}
              className="mt-6 flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-2 text-[13px] font-medium transition active:scale-[0.98]"
              style={{
                background: "var(--bg-subtle)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <span>查看全部 {projects.length} 个项目</span>
            </button>
          ) : (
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
          )}
        </div>
      ) : (
        <>
          {viewMode === "list" ? (
            /* Structured List View */
            <div className="apple-card overflow-hidden rounded-[18px]">
              {/* Desktop Column Header */}
              <div
                className="hidden items-center gap-4 px-5 py-2.5 text-[11.5px] font-medium md:grid md:grid-cols-[minmax(0,1fr)_120px_184px_86px_92px] lg:grid-cols-[minmax(0,1fr)_124px_196px_118px_88px_92px]"
                style={{
                  background: "var(--bg-canvas)",
                  color: "var(--text-tertiary)",
                  borderBottom: "1px solid var(--border-subtle)",
                }}
              >
                <span>项目</span>
                <span>视频规格</span>
                <span>状态与进度</span>
                <span className="hidden lg:block">耗时 / 费用</span>
                <span className="text-right">更新时间</span>
                <span className="pr-1 text-right">操作</span>
              </div>

              {/* Rows */}
              <div>
                {paginated.map((proj, idx) => {
                  const { isRunning, barWidth, barColor } = getProjectProgress(proj);
                  const resolutionText =
                    proj.width && proj.height ? `${proj.width}×${proj.height}` : "—";

                  return (
                    <div
                      key={proj.project_id}
                      role="button"
                      tabIndex={0}
                      onClick={() => onOpenProject(proj.project_id)}
                      onKeyDown={(e) => handleRowKeyDown(e, proj.project_id)}
                      className="apple-list-row group grid cursor-pointer grid-cols-1 items-center gap-3 px-4 py-3.5 text-left outline-none sm:px-5 md:grid-cols-[minmax(0,1fr)_120px_184px_86px_92px] md:gap-4 lg:grid-cols-[minmax(0,1fr)_124px_196px_118px_88px_92px]"
                      style={{
                        borderTop: idx > 0 ? "1px solid var(--border-subtle)" : undefined,
                      }}
                    >
                      {/* Col 1: Thumbnail + Title & Metadata */}
                      <div className="flex min-w-0 items-center gap-3.5">
                        <div className="relative h-[54px] w-[96px] shrink-0 overflow-hidden rounded-[10px] bg-[#141519]">
                          {proj.thumbnail_url ? (
                            <img
                              src={proj.thumbnail_url}
                              alt={proj.title}
                              loading="lazy"
                              className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.04]"
                            />
                          ) : (
                            <div className="flex h-full w-full items-center justify-center text-zinc-600">
                              <Film className="h-5 w-5 opacity-60" strokeWidth={1.5} />
                            </div>
                          )}
                          {isRunning && (
                            <span
                              className="animate-pulse-dot absolute top-1.5 left-1.5 h-2 w-2 rounded-full ring-2 ring-black/40"
                              style={{ background: "var(--accent)" }}
                            />
                          )}
                        </div>

                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <h3 className="truncate text-[14.5px] font-semibold tracking-tight">
                              {proj.title}
                            </h3>
                            {proj.source_type === "remote" && (
                              <span
                                title="远程视频源"
                                className="inline-flex shrink-0 items-center"
                                style={{ color: "var(--text-tertiary)" }}
                              >
                                <Globe className="h-3.5 w-3.5" strokeWidth={1.8} />
                              </span>
                            )}
                          </div>

                          <div
                            className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11.5px]"
                            style={{ color: "var(--text-tertiary)" }}
                          >
                            <span
                              className="rounded-md px-1.5 py-0.5 font-medium"
                              style={{
                                background: "var(--bg-subtle)",
                                color: "var(--text-secondary)",
                              }}
                            >
                              {solutionLabel(proj.solution)}
                            </span>
                            <span
                              className="tabular-nums rounded-md px-1.5 py-0.5 font-medium"
                              style={{
                                background: "var(--accent-soft)",
                                color: "var(--accent)",
                              }}
                            >
                              {languagePairBadge(proj.source_lang, proj.target_lang)}
                            </span>
                            <span>{categoryLabel(proj.category)}</span>
                            {/* Compact specs on small screens */}
                            <span className="tabular-nums md:hidden">
                              · {formatDurationCompact(proj.duration_sec)}
                              {proj.width && proj.height ? ` · ${resolutionText}` : ""}
                            </span>
                          </div>
                        </div>

                        {/* Mobile quick actions */}
                        <div className="flex shrink-0 items-center gap-1 md:hidden">
                          <button
                            type="button"
                            onClick={(e) => handleReveal(e, proj.dir_path)}
                            title="在 Finder 中打开目录"
                            aria-label="在 Finder 中打开目录"
                            className="apple-icon-btn flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg"
                          >
                            <FolderOpen className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={deletingId === proj.project_id}
                            onClick={(e) => void handleDelete(e, proj)}
                            title="删除项目"
                            aria-label="删除项目"
                            className="apple-icon-btn-danger flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg disabled:opacity-40"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      {/* Col 2: Video Specs (md+) */}
                      <div className="tabular-nums hidden flex-col justify-center md:flex">
                        <span
                          className="text-[13px] font-medium"
                          style={{ color: "var(--text-primary)" }}
                        >
                          {formatDurationCompact(proj.duration_sec)}
                        </span>
                        <span className="mt-0.5 text-[11.5px]" style={{ color: "var(--text-tertiary)" }}>
                          {resolutionText}
                        </span>
                      </div>

                      {/* Col 3: Status + Progress */}
                      <div className="flex min-w-0 flex-col justify-center">
                        <div className="flex items-center justify-between gap-2 text-[12px]">
                          <div className="min-w-0 truncate">
                            <ProjectStatusBadge proj={proj} />
                          </div>
                          {proj.total_stages > 0 && (
                            <span
                              className="tabular-nums shrink-0 text-[11px]"
                              style={{ color: "var(--text-tertiary)" }}
                            >
                              {proj.completed_stages}/{proj.total_stages}
                            </span>
                          )}
                        </div>
                        <div
                          className="mt-2 h-1.5 w-full overflow-hidden rounded-full"
                          style={{ background: "var(--bg-subtle)" }}
                        >
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${barWidth}%`,
                              background: barColor,
                            }}
                          />
                        </div>
                        {/* Mobile footer stats */}
                        <div
                          className="tabular-nums mt-1.5 flex items-center justify-between text-[11.5px] md:hidden"
                          style={{ color: "var(--text-tertiary)" }}
                        >
                          <span>
                            耗时 {formatDurationCompact(proj.total_elapsed_sec)} ·{" "}
                            {formatCostCny(proj.estimated_cost_cny)}
                          </span>
                          <span title={formatDateTime(proj.updated_at)}>
                            {formatRelativeTime(proj.updated_at)}
                          </span>
                        </div>
                      </div>

                      {/* Col 4: Elapsed & Cost (lg+) */}
                      <div className="tabular-nums hidden flex-col justify-center lg:flex">
                        <span className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
                          {formatDurationCompact(proj.total_elapsed_sec)}
                        </span>
                        <span className="mt-0.5 text-[11.5px]" style={{ color: "var(--text-tertiary)" }}>
                          {formatCostCny(proj.estimated_cost_cny)}
                        </span>
                      </div>

                      {/* Col 5: Updated At (md+) */}
                      <div
                        className="tabular-nums hidden items-center justify-end text-[12px] md:flex"
                        style={{ color: "var(--text-tertiary)" }}
                        title={formatDateTime(proj.updated_at)}
                      >
                        {formatRelativeTime(proj.updated_at)}
                      </div>

                      {/* Col 6: Actions (md+) */}
                      <div className="hidden items-center justify-end gap-0.5 md:flex">
                        <button
                          type="button"
                          onClick={(e) => handleReveal(e, proj.dir_path)}
                          title="在 Finder 中打开目录"
                          aria-label="在 Finder 中打开目录"
                          className="apple-icon-btn flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg"
                        >
                          <FolderOpen className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          disabled={deletingId === proj.project_id}
                          onClick={(e) => void handleDelete(e, proj)}
                          title="删除项目"
                          aria-label="删除项目"
                          className="apple-icon-btn-danger flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg disabled:opacity-40"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                        <ChevronRight
                          className="ml-0.5 h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5"
                          style={{ color: "var(--text-tertiary)" }}
                          strokeWidth={1.8}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            /* Project Cards Gallery */
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {paginated.map((proj) => {
                const { barWidth, barColor } = getProjectProgress(proj);

                return (
                  <div
                    key={proj.project_id}
                    role="button"
                    tabIndex={0}
                    onClick={() => onOpenProject(proj.project_id)}
                    onKeyDown={(e) => handleRowKeyDown(e, proj.project_id)}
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
                        <span className="tabular-nums rounded-full bg-black/58 px-2 py-0.5 text-[11px] font-medium text-white/95 backdrop-blur-md">
                          {languagePairBadge(proj.source_lang, proj.target_lang)}
                        </span>
                        {proj.source_type === "remote" && (
                          <span
                            title="远程视频源"
                            className="flex items-center gap-1 rounded-full bg-black/58 px-2 py-0.5 text-[11px] text-white/90 backdrop-blur-md"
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
                          className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-black/62 text-white backdrop-blur-md transition hover:bg-black/80"
                        >
                          <FolderOpen className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          disabled={deletingId === proj.project_id}
                          onClick={(e) => void handleDelete(e, proj)}
                          title="删除项目"
                          aria-label="删除项目"
                          className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-black/62 text-white backdrop-blur-md transition hover:bg-red-600/90 disabled:opacity-40"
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
                          <ProjectStatusBadge proj={proj} />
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
                              width: `${barWidth}%`,
                              background: barColor,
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
          )}

          {/* Pagination Footer */}
          <PaginationBar
            totalItems={filteredAndSorted.length}
            page={safePage}
            pageSize={pageSize}
            pageSizeOptions={pageSizeOptions}
            onPageChange={handlePageChange}
            onPageSizeChange={handlePageSizeChange}
          />
        </>
      )}
    </main>
  );
}
