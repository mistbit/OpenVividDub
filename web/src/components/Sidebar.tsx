import {
  Activity,
  Cpu,
  Film,
  FolderOpen,
  Layers,
  Moon,
  Sun,
  X,
} from "lucide-react";
import { useMemo } from "react";
import type { JobRecord, ProjectSummary, SystemInfo } from "../api/types";
import { isProjectDone, isProjectNeedsAttention } from "../utils/projectMetrics";
import type { TabKey } from "../utils/routes";

interface SidebarProps {
  activeTab: TabKey;
  activeProjectId: string | null;
  projects: ProjectSummary[];
  jobs: JobRecord[];
  systemInfo?: SystemInfo;
  isDarkMode: boolean;
  isCollapsed?: boolean;
  isMobileOpen?: boolean;
  onCloseMobile?: () => void;
  onNavigate: (tab: TabKey) => void;
  onSelectProject: (projectId: string) => void;
  onToggleTheme: () => void;
  onRevealWorkDir: () => void;
}

export function Sidebar({
  activeTab,
  activeProjectId,
  projects,
  jobs,
  systemInfo,
  isDarkMode,
  isCollapsed = false,
  isMobileOpen = false,
  onCloseMobile,
  onNavigate,
  onSelectProject,
  onToggleTheme,
  onRevealWorkDir,
}: SidebarProps) {
  const activeJobCount = jobs.filter(
    (j) => j.status === "running" || j.status === "queued",
  ).length;
  const runningJob = jobs.find((j) => j.status === "running");

  const recentProjects = useMemo(() => {
    const sorted = [...projects].sort(
      (a, b) => (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0),
    );
    const top = sorted.slice(0, 4);
    if (activeProjectId && !top.some((p) => p.project_id === activeProjectId)) {
      const current = projects.find((p) => p.project_id === activeProjectId);
      if (current) {
        return [current, ...top.slice(0, 3)];
      }
    }
    return top;
  }, [projects, activeProjectId]);

  const envReady = Boolean(systemInfo?.ffmpeg_ready && systemInfo?.llm_configured);

  const handleNav = (tab: TabKey) => {
    onNavigate(tab);
    onCloseMobile?.();
  };

  const handleOpenProject = (pid: string) => {
    onSelectProject(pid);
    onCloseMobile?.();
  };

  const navBtnClass = (active: boolean) =>
    `w-full flex items-center justify-between px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
      active
        ? "bg-[#007AFF] text-white shadow-xs"
        : "text-[#1D1D1F] dark:text-[#E5E5EA] hover:bg-black/[0.045] dark:hover:bg-white/[0.06]"
    }`;

  const badgeClass = (active: boolean) =>
    `text-[11px] px-1.5 py-0.5 rounded-full font-semibold tabular-nums leading-none ${
      active
        ? "bg-white/20 text-white"
        : "bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]"
    }`;

  const sidebarContent = (
    <div className="flex flex-col h-full select-none">
      {/* Brand Header */}
      <div className="h-14 px-5 flex items-center justify-between gap-2.5 border-b border-black/[0.05] dark:border-white/[0.06] shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <img
            src="/favicon.svg"
            alt="OpenVividDub Logo"
            className="w-8 h-8 rounded-xl shadow-[0_2px_8px_rgba(0,122,255,0.24)] shrink-0"
          />
          <div className="min-w-0">
            <div className="font-bold text-sm leading-tight tracking-tight text-[#1D1D1F] dark:text-white truncate">
              OpenVividDub
            </div>
            <div className="text-[11px] leading-tight text-[#6E6E73] dark:text-[#AEAEB2] font-medium truncate">
              视频本地化工作室
            </div>
          </div>
        </div>
        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="关闭导航栏"
            className="lg:hidden p-1.5 rounded-lg text-[#6E6E73] hover:bg-black/[0.05] dark:hover:bg-white/[0.08] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Sidebar Nav Groups */}
      <nav className="flex-1 overflow-y-auto px-3 py-3.5 space-y-5 text-[13px]">
        {/* Group 1: 工作总览 */}
        <div>
          <div className="px-3 pb-1.5 text-[11px] font-semibold tracking-wider text-[#6E6E73] dark:text-[#8E8E93] uppercase">
            工作总览
          </div>
          <div className="space-y-0.5">
            <button
              type="button"
              onClick={() => handleNav("overview")}
              className={navBtnClass(activeTab === "overview")}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Activity
                  className={`w-4 h-4 shrink-0 ${activeTab === "overview" ? "text-white" : "text-[#007AFF]"}`}
                />
                <span className="truncate">工作室概览</span>
              </span>
            </button>
          </div>
        </div>

        {/* Group 2: 制作与项目 */}
        <div>
          <div className="px-3 pb-1.5 text-[11px] font-semibold tracking-wider text-[#6E6E73] dark:text-[#8E8E93] uppercase">
            制作与项目
          </div>
          <div className="space-y-0.5">
            <button
              type="button"
              onClick={() => handleNav("projects")}
              className={navBtnClass(activeTab === "projects")}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Film
                  className={`w-4 h-4 shrink-0 ${activeTab === "projects" ? "text-white" : "text-[#007AFF]"}`}
                />
                <span className="truncate">全部项目</span>
              </span>
              <span className={badgeClass(activeTab === "projects")}>{projects.length}</span>
            </button>

            {recentProjects.length > 0 && (
              <div className="pt-2 space-y-0.5">
                <div className="px-3 pb-1 text-[10.5px] font-medium text-[#86868B] dark:text-[#8E8E93]">
                  最近项目
                </div>
                {recentProjects.map((proj) => {
                  const isActiveProj =
                    activeTab === "studio" && activeProjectId === proj.project_id;
                  const isRunning = proj.active_job_status === "running";
                  const done = isProjectDone(proj);
                  const attention = isProjectNeedsAttention(proj);
                  const dotColor = isActiveProj
                    ? "bg-white"
                    : isRunning
                      ? "bg-[#007AFF] animate-pulse"
                      : done
                        ? "bg-[#34C759]"
                        : attention
                          ? "bg-[#FF9500]"
                          : "bg-[#8E8E93]";

                  return (
                    <button
                      key={proj.project_id}
                      type="button"
                      onClick={() => handleOpenProject(proj.project_id)}
                      title={proj.title}
                      className={navBtnClass(isActiveProj)}
                    >
                      <span className="flex items-center gap-2.5 min-w-0">
                        <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${dotColor}`} />
                        <span className="truncate text-[12.5px]">{proj.title}</span>
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Group 3: 算力与任务 */}
        <div>
          <div className="px-3 pb-1.5 text-[11px] font-semibold tracking-wider text-[#6E6E73] dark:text-[#8E8E93] uppercase">
            算力与任务
          </div>
          <div className="space-y-0.5">
            <button
              type="button"
              onClick={() => handleNav("queue")}
              className={navBtnClass(activeTab === "queue")}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Layers
                  className={`w-4 h-4 shrink-0 ${activeTab === "queue" ? "text-white" : "text-[#FF9500]"}`}
                />
                <span className="truncate">算力任务队列</span>
              </span>
              {(activeJobCount > 0 || jobs.length > 0) && (
                <span className={badgeClass(activeTab === "queue")}>
                  {activeJobCount > 0 ? activeJobCount : jobs.length}
                </span>
              )}
            </button>
          </div>
        </div>

        {/* Group 4: 系统与引擎 */}
        <div>
          <div className="px-3 pb-1.5 text-[11px] font-semibold tracking-wider text-[#6E6E73] dark:text-[#8E8E93] uppercase">
            系统与引擎
          </div>
          <div className="space-y-0.5">
            <button
              type="button"
              onClick={() => handleNav("system")}
              className={navBtnClass(activeTab === "system")}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Cpu
                  className={`w-4 h-4 shrink-0 ${activeTab === "system" ? "text-white" : "text-[#5856D6]"}`}
                />
                <span className="truncate">本地引擎与环境</span>
              </span>
              {systemInfo && (
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    activeTab === "system"
                      ? "bg-white"
                      : envReady
                        ? "bg-[#34C759]"
                        : "bg-[#FF9500]"
                  }`}
                />
              )}
            </button>
          </div>
        </div>
      </nav>

      {/* Engine Status & Preferences Footer */}
      <div className="p-3.5 border-t border-black/[0.05] dark:border-white/[0.06] bg-white/45 dark:bg-white/[0.02] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className={`w-8 h-8 rounded-full flex items-center justify-center text-xs font-semibold shadow-xs shrink-0 ${
              runningJob
                ? "bg-[#007AFF] text-white"
                : "bg-[#1D1D1F] dark:bg-white text-white dark:text-[#1D1D1F]"
            }`}
          >
            {runningJob ? (
              <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
            ) : (
              "M"
            )}
          </div>
          <div className="min-w-0">
            <div className="text-xs font-semibold text-[#1D1D1F] dark:text-white truncate">
              {runningJob ? "本地算力运行中" : "本地引擎空闲"}
            </div>
            <div className="text-[11px] text-[#6E6E73] dark:text-[#AEAEB2] truncate">
              {systemInfo
                ? `${systemInfo.platform === "darwin" ? "Apple Silicon" : systemInfo.platform} · ${
                    systemInfo.ffmpeg_ready ? "FFmpeg 就绪" : "缺 FFmpeg"
                  }`
                : "连接本地服务…"}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-0.5 shrink-0">
          <button
            type="button"
            onClick={onRevealWorkDir}
            disabled={!systemInfo?.work_dir}
            className="p-1.5 rounded-lg hover:bg-black/[0.06] dark:hover:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2] hover:text-[#1D1D1F] dark:hover:text-white transition cursor-pointer disabled:opacity-40"
            title="在 Finder 中打开工作目录"
          >
            <FolderOpen className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            className="p-1.5 rounded-lg hover:bg-black/[0.06] dark:hover:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2] transition cursor-pointer"
            title={isDarkMode ? "切回浅色模式" : "切换深色模式"}
          >
            {isDarkMode ? (
              <Sun className="w-4 h-4 text-[#FF9500]" />
            ) : (
              <Moon className="w-4 h-4 text-[#5856D6]" />
            )}
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop Static Sidebar */}
      {!isCollapsed && (
        <aside className="hidden lg:flex w-[244px] apple-glass border-r border-black/[0.06] dark:border-white/[0.08] flex-col shrink-0 z-30">
          {sidebarContent}
        </aside>
      )}

      {/* Mobile / Narrow Tablet Slide-in Sidebar */}
      {isMobileOpen && (
        <div
          className="fixed inset-0 z-40 lg:hidden bg-black/30 backdrop-blur-xs flex"
          onClick={onCloseMobile}
        >
          <aside
            className="w-[260px] max-w-[82vw] h-full apple-glass border-r border-black/[0.08] dark:border-white/[0.1] shadow-2xl apple-fade"
            onClick={(e) => e.stopPropagation()}
          >
            {sidebarContent}
          </aside>
        </div>
      )}
    </>
  );
}
