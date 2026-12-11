import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  RefreshCw,
  Search,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import type { JobRecord } from "./api/types";
import { CommandPalette } from "./components/CommandPalette";
import { NewProjectModal } from "./components/NewProjectModal";
import { Sidebar } from "./components/Sidebar";
import { ToastHost } from "./components/ToastHost";
import { OverviewPage } from "./pages/OverviewPage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { QueuePage } from "./pages/QueuePage";
import { StudioPage } from "./pages/StudioPage";
import { SystemPage } from "./pages/SystemPage";
import { applyDarkClassToDom, useAppStore } from "./store/useAppStore";
import {
  buildHashRoute,
  parseHashRoute,
  type ProjectFilterMode,
  TAB_META,
  type TabKey,
} from "./utils/routes";

export function App() {
  const queryClient = useQueryClient();
  const isDarkMode = useAppStore((s) => s.isDarkMode);
  const toggleTheme = useAppStore((s) => s.toggleTheme);
  const jobs = useAppStore((s) => s.jobs);
  const setJobs = useAppStore((s) => s.setJobs);
  const upsertJob = useAppStore((s) => s.upsertJob);
  const appendJobLog = useAppStore((s) => s.appendJobLog);
  const pushToast = useAppStore((s) => s.pushToast);

  const [initialRoute] = useState(() => parseHashRoute(window.location.hash));
  const [activeTab, setActiveTab] = useState<TabKey>(initialRoute.tab);
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(
    initialRoute.projectId,
  );
  const [projectsFilter, setProjectsFilter] = useState<ProjectFilterMode | undefined>(
    initialRoute.filter,
  );

  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [isCommandOpen, setIsCommandOpen] = useState(false);
  const [newModalOpen, setNewModalOpen] = useState(false);

  // Sync light/dark theme class on <html>
  useEffect(() => {
    applyDarkClassToDom(isDarkMode);
  }, [isDarkMode]);

  // Global Cmd/Ctrl + K Command Palette shortcut
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setIsCommandOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  // Sync browser hash navigation
  useEffect(() => {
    const onHashChange = () => {
      const r = parseHashRoute(window.location.hash);
      setActiveTab(r.tab);
      setSelectedProjectId(r.projectId);
      if (r.filter) setProjectsFilter(r.filter);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const navigateTo = useCallback(
    (tab: TabKey, opts?: { projectId?: string | null; filter?: ProjectFilterMode }) => {
      const nextProj = tab === "studio" ? opts?.projectId ?? selectedProjectId : null;
      setActiveTab(tab);
      setSelectedProjectId(nextProj ?? null);
      if (tab === "projects" && opts?.filter) {
        setProjectsFilter(opts.filter);
      } else if (tab === "projects") {
        setProjectsFilter("all");
      }
      window.location.hash = buildHashRoute(tab, {
        projectId: nextProj,
        filter: opts?.filter,
      });
    },
    [selectedProjectId],
  );

  const navigateToProject = useCallback(
    (pid: string | null) => {
      if (pid) {
        navigateTo("studio", { projectId: pid });
      } else {
        navigateTo("projects");
      }
    },
    [navigateTo],
  );

  // Subscribe to Server-Sent Events for real-time job progress & logs
  useEffect(() => {
    let es: EventSource | null = null;
    let reconnectTimer: number | null = null;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      es = new EventSource("/api/events");
      es.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data) as {
            type: string;
            jobs?: JobRecord[];
            job?: JobRecord;
            job_id?: string;
            project_id?: string;
            line?: string;
          };
          if (msg.type === "snapshot" && msg.jobs) {
            setJobs(msg.jobs);
          } else if (msg.type === "job_update" && msg.job) {
            const prev = useAppStore.getState().jobs.find((j) => j.job_id === msg.job?.job_id);
            upsertJob(msg.job);
            if (prev && prev.status !== msg.job.status) {
              if (msg.job.status === "completed") {
                pushToast(`「${msg.job.project_title}」${msg.job.message}`, "success");
              } else if (msg.job.status === "failed") {
                pushToast(`「${msg.job.project_title}」执行失败：${msg.job.error ?? ""}`, "error");
              }
            }
            void queryClient.invalidateQueries({ queryKey: ["projects"] });
            void queryClient.invalidateQueries({ queryKey: ["project", msg.job.project_id] });
          } else if (msg.type === "job_log" && msg.job_id && msg.line) {
            appendJobLog(msg.job_id, msg.line);
          } else if (msg.type === "project_updated" && msg.project_id) {
            void queryClient.invalidateQueries({ queryKey: ["projects"] });
            void queryClient.invalidateQueries({ queryKey: ["project", msg.project_id] });
            void queryClient.invalidateQueries({ queryKey: ["review", msg.project_id] });
          }
        } catch {
          // ignore malformed event
        }
      };
      es.onerror = () => {
        es?.close();
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2500);
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      es?.close();
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
    };
  }, [appendJobLog, pushToast, queryClient, setJobs, upsertJob]);

  const {
    data: systemInfo,
    isLoading: loadingSystem,
    isFetching: fetchingSystem,
  } = useQuery({
    queryKey: ["system-info"],
    queryFn: api.getSystemInfo,
    staleTime: 60_000,
  });

  const {
    data: projects = [],
    isLoading: loadingProjects,
    isFetching: fetchingProjects,
  } = useQuery({
    queryKey: ["projects"],
    queryFn: api.listProjects,
  });

  const { data: initialJobs } = useQuery({
    queryKey: ["jobs"],
    queryFn: api.listJobs,
    staleTime: 10_000,
  });

  useEffect(() => {
    if (initialJobs && useAppStore.getState().jobs.length === 0 && initialJobs.length > 0) {
      setJobs(initialJobs);
    }
  }, [initialJobs, setJobs]);

  const handleRefreshAll = useCallback(async () => {
    const tasks: Promise<unknown>[] = [
      queryClient.invalidateQueries({ queryKey: ["projects"] }),
      queryClient.invalidateQueries({ queryKey: ["system-info"] }),
      queryClient.invalidateQueries({ queryKey: ["jobs"] }),
    ];
    if (selectedProjectId) {
      tasks.push(
        queryClient.invalidateQueries({ queryKey: ["project", selectedProjectId] }),
        queryClient.invalidateQueries({ queryKey: ["review", selectedProjectId] }),
      );
    }
    await Promise.all(tasks);
  }, [queryClient, selectedProjectId]);

  const handleRevealWorkDir = useCallback(() => {
    if (!systemInfo?.work_dir) return;
    void api.revealPath(systemInfo.work_dir).catch((err) => {
      pushToast(err instanceof Error ? err.message : "打开目录失败", "error");
    });
  }, [systemInfo?.work_dir, pushToast]);

  const handleCancelJob = useCallback(
    async (jobId: string) => {
      try {
        await api.cancelJob(jobId);
        pushToast("已发送停止指令", "info");
      } catch (err) {
        pushToast(err instanceof Error ? err.message : "取消任务失败", "error");
      }
    },
    [pushToast],
  );

  const handleCopyPath = useCallback(
    (path: string) => {
      if (navigator.clipboard) {
        void navigator.clipboard.writeText(path);
        pushToast("已复制工作区路径", "success");
      }
    },
    [pushToast],
  );

  const runningJob = jobs.find((j) => j.status === "running");
  const queuedCount = jobs.filter((j) => j.status === "queued").length;
  const activeProjectTitle = selectedProjectId
    ? projects.find((p) => p.project_id === selectedProjectId)?.title ?? selectedProjectId
    : undefined;
  const currentMeta =
    activeTab !== "studio" ? TAB_META[activeTab] : { group: "制作与项目", page: "项目工作台" };

  const isRefreshing = fetchingProjects || fetchingSystem;

  return (
    <div className="h-screen bg-[#F5F5F7] dark:bg-[#1C1C1E] text-[#1D1D1F] dark:text-[#E5E5EA] flex overflow-hidden">
      <Sidebar
        activeTab={activeTab}
        activeProjectId={selectedProjectId}
        projects={projects}
        jobs={jobs}
        systemInfo={systemInfo}
        isDarkMode={isDarkMode}
        isCollapsed={isSidebarCollapsed}
        isMobileOpen={isMobileSidebarOpen}
        onCloseMobile={() => setIsMobileSidebarOpen(false)}
        onNavigate={(tab) => navigateTo(tab)}
        onSelectProject={(pid) => navigateToProject(pid)}
        onToggleTheme={toggleTheme}
        onRevealWorkDir={handleRevealWorkDir}
      />

      <div className="flex-1 flex flex-col overflow-hidden min-w-0">
        {/* Top Frosted Header */}
        <header className="h-14 bg-white/80 dark:bg-[#1C1C1E]/85 backdrop-blur-2xl border-b border-black/[0.05] dark:border-white/[0.06] px-4 lg:px-7 flex items-center justify-between gap-4 shrink-0 z-10 select-none">
          <div className="flex items-center gap-2 text-xs text-[#6E6E73] dark:text-[#AEAEB2] whitespace-nowrap min-w-0">
            <button
              type="button"
              onClick={() => setIsMobileSidebarOpen(true)}
              aria-label="打开导航栏"
              className="lg:hidden p-1.5 rounded-lg hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-[#1D1D1F] dark:text-white cursor-pointer"
            >
              <Menu className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={() => setIsSidebarCollapsed((v) => !v)}
              aria-label={isSidebarCollapsed ? "展开侧边栏" : "收起侧边栏"}
              title={isSidebarCollapsed ? "展开侧边栏" : "收起侧边栏"}
              className="hidden lg:inline-flex p-1.5 rounded-lg hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2] hover:text-[#1D1D1F] dark:hover:text-white transition cursor-pointer"
            >
              {isSidebarCollapsed ? (
                <PanelLeftOpen className="w-4 h-4" />
              ) : (
                <PanelLeftClose className="w-4 h-4" />
              )}
            </button>

            {activeTab === "studio" ? (
              <>
                <button
                  type="button"
                  onClick={() => navigateTo("projects")}
                  className="hidden sm:inline hover:text-[#007AFF] hover:underline cursor-pointer transition"
                >
                  全部项目
                </button>
                <span className="hidden sm:inline text-[#C7C7CC] dark:text-[#636366]">›</span>
                <span className="font-semibold text-[#1D1D1F] dark:text-white text-sm truncate">
                  {activeProjectTitle || "项目工作台"}
                </span>
              </>
            ) : (
              <>
                <span className="hidden sm:inline">{currentMeta.group}</span>
                <span className="hidden sm:inline text-[#C7C7CC] dark:text-[#636366]">›</span>
                <span className="font-semibold text-[#1D1D1F] dark:text-white text-sm truncate">
                  {currentMeta.page}
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {/* Spotlight Search Trigger */}
            <button
              type="button"
              onClick={() => setIsCommandOpen(true)}
              className="flex items-center gap-2 pl-3 pr-2.5 py-1.5 bg-[#EAEAEA]/80 dark:bg-[#2C2C2E] hover:bg-[#E0E0E5] dark:hover:bg-[#3A3A3C] rounded-lg text-xs text-[#6E6E73] dark:text-[#AEAEB2] transition cursor-pointer w-32 sm:w-52"
            >
              <Search className="w-3.5 h-3.5 shrink-0" />
              <span className="flex-1 text-left text-xs truncate">搜索 / 跳转...</span>
              <kbd className="hidden sm:inline px-1.5 py-0.5 rounded text-[10px] font-mono bg-white dark:bg-[#1C1C1E] text-[#6E6E73] dark:text-[#AEAEB2] shadow-2xs">
                ⌘K
              </kbd>
            </button>

            {/* Live Engine Pill */}
            <button
              type="button"
              onClick={() => navigateTo("queue")}
              className={`hidden md:flex items-center gap-1.5 px-3 py-1 rounded-full text-[11px] font-semibold border transition cursor-pointer whitespace-nowrap ${
                runningJob
                  ? "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF] border-[#007AFF]/25"
                  : queuedCount > 0
                    ? "bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340] border-[#FF9500]/25"
                    : "bg-black/[0.04] dark:bg-white/[0.06] text-[#6E6E73] dark:text-[#AEAEB2] border-transparent hover:bg-black/[0.07] dark:hover:bg-white/[0.1]"
              }`}
              title="查看算力任务队列"
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  runningJob
                    ? "bg-[#007AFF] animate-pulse"
                    : queuedCount > 0
                      ? "bg-[#FF9500]"
                      : "bg-[#34C759]"
                }`}
              />
              <span className="max-w-[160px] truncate">
                {runningJob
                  ? `${runningJob.message} (${Math.round(runningJob.progress * 100)}%)`
                  : queuedCount > 0
                    ? `${queuedCount} 项排队`
                    : "本地引擎空闲"}
              </span>
            </button>

            {/* Refresh Button */}
            <button
              type="button"
              onClick={() => void handleRefreshAll()}
              className="p-1.5 rounded-lg bg-white dark:bg-[#2C2C2E] border border-black/[0.08] dark:border-white/[0.08] hover:bg-black/[0.03] dark:hover:bg-white/[0.08] text-[#1D1D1F] dark:text-white transition cursor-pointer shadow-2xs"
              title="刷新工作区数据"
              aria-label="刷新工作区数据"
            >
              <RefreshCw
                className={`w-4 h-4 ${
                  isRefreshing ? "animate-spin text-[#007AFF]" : "text-[#6E6E73] dark:text-[#AEAEB2]"
                }`}
              />
            </button>

            {/* Primary CTA */}
            <button
              type="button"
              onClick={() => setNewModalOpen(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#007AFF] hover:bg-[#0062CC] text-white text-xs font-semibold shadow-xs transition cursor-pointer active:scale-[0.98]"
            >
              <Plus className="w-3.5 h-3.5" strokeWidth={2.4} />
              <span className="hidden sm:inline">新建项目</span>
            </button>
          </div>
        </header>

        {/* Scrollable Content Canvas */}
        <main className="flex-1 overflow-y-auto p-5 lg:p-7 relative">
          <div
            className={`${activeTab === "studio" ? "max-w-[1560px]" : "max-w-[1440px]"} mx-auto w-full`}
          >
            {activeTab === "overview" && (
              <OverviewPage
                projects={projects}
                jobs={jobs}
                systemInfo={systemInfo}
                loading={loadingProjects}
                onOpenProject={(pid) => navigateToProject(pid)}
                onNavigate={(tab, filter) => navigateTo(tab, { filter })}
                onOpenNewProject={() => setNewModalOpen(true)}
                onRevealWorkDir={handleRevealWorkDir}
              />
            )}

            {activeTab === "projects" && (
              <ProjectsPage
                projects={projects}
                loading={loadingProjects}
                initialFilter={projectsFilter}
                onOpenProject={(pid) => navigateToProject(pid)}
                onOpenNewProject={() => setNewModalOpen(true)}
                onDeleted={() => void queryClient.invalidateQueries({ queryKey: ["projects"] })}
              />
            )}

            {activeTab === "studio" && selectedProjectId && (
              <StudioPage
                key={selectedProjectId}
                projectId={selectedProjectId}
                onBackToProjects={() => navigateTo("projects")}
              />
            )}

            {activeTab === "queue" && (
              <QueuePage
                jobs={jobs}
                onOpenProject={(pid) => navigateToProject(pid)}
                onCancelJob={handleCancelJob}
              />
            )}

            {activeTab === "system" && (
              <SystemPage
                systemInfo={systemInfo}
                loading={loadingSystem}
                onRevealWorkDir={handleRevealWorkDir}
                onCopyPath={handleCopyPath}
              />
            )}
          </div>
        </main>
      </div>

      <ToastHost />

      <CommandPalette
        isOpen={isCommandOpen}
        onClose={() => setIsCommandOpen(false)}
        onNavigate={(tab) => navigateTo(tab)}
        onSelectProject={(pid) => navigateToProject(pid)}
        onOpenNewProject={() => setNewModalOpen(true)}
        onRefresh={() => void handleRefreshAll()}
        onRevealWorkDir={handleRevealWorkDir}
        onToggleTheme={toggleTheme}
        isDarkMode={isDarkMode}
        projects={projects}
      />

      <NewProjectModal
        open={newModalOpen}
        systemInfo={systemInfo}
        onClose={() => setNewModalOpen(false)}
        onCreated={(pid) => {
          void queryClient.invalidateQueries({ queryKey: ["projects"] });
          navigateToProject(pid);
        }}
      />
    </div>
  );
}

export default App;
