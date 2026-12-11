import type React from "react";
import { useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Film,
  FolderOpen,
  Layers,
  Moon,
  Plus,
  RefreshCw,
  Search,
  Sun,
  X,
} from "lucide-react";
import type { ProjectSummary } from "../api/types";
import { languagePairBadge, solutionLabel } from "../utils/format";
import type { TabKey } from "../utils/routes";

export interface CommandItem {
  id: string;
  title: string;
  subtitle?: string;
  category: "项目" | "导航" | "操作" | "系统";
  icon: React.ReactNode;
  action: () => void;
}

interface CommandPaletteProps {
  isOpen: boolean;
  onClose: () => void;
  onNavigate: (tabKey: TabKey) => void;
  onSelectProject: (projectId: string) => void;
  onOpenNewProject: () => void;
  onRefresh: () => void;
  onRevealWorkDir: () => void;
  onToggleTheme: () => void;
  isDarkMode: boolean;
  projects: ProjectSummary[];
}

export function CommandPalette({
  isOpen,
  onClose,
  onNavigate,
  onSelectProject,
  onOpenNewProject,
  onRefresh,
  onRevealWorkDir,
  onToggleTheme,
  isDarkMode,
  projects,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);

  useEffect(() => {
    if (isOpen) {
      setQuery("");
      setSelectedIndex(0);
    }
  }, [isOpen]);

  const baseItems: CommandItem[] = [
    {
      id: "nav-overview",
      title: "工作室概览",
      subtitle: "查看项目交付指标、7 日产出活跃趋势与本地算力状态",
      category: "导航",
      icon: <Activity className="w-4 h-4 text-[#007AFF]" />,
      action: () => {
        onNavigate("overview");
        onClose();
      },
    },
    {
      id: "nav-projects",
      title: "全部项目台账",
      subtitle: "检索、筛选与管理全部本地化视频项目",
      category: "导航",
      icon: <Film className="w-4 h-4 text-[#007AFF]" />,
      action: () => {
        onNavigate("projects");
        onClose();
      },
    },
    {
      id: "nav-queue",
      title: "算力任务队列",
      subtitle: "监控流水线运行状态、查看实时日志或停止任务",
      category: "导航",
      icon: <Layers className="w-4 h-4 text-[#FF9500]" />,
      action: () => {
        onNavigate("queue");
        onClose();
      },
    },
    {
      id: "nav-system",
      title: "本地引擎与环境",
      subtitle: "检查 FFmpeg、翻译 API 与本地 ASR/TTS 引擎配置",
      category: "导航",
      icon: <Cpu className="w-4 h-4 text-[#5856D6]" />,
      action: () => {
        onNavigate("system");
        onClose();
      },
    },
    {
      id: "act-new",
      title: "新建本地化项目",
      subtitle: "导入本机视频或嗅探 B 站 / YouTube 链接开始处理",
      category: "操作",
      icon: <Plus className="w-4 h-4 text-[#007AFF]" />,
      action: () => {
        onClose();
        onOpenNewProject();
      },
    },
    {
      id: "act-refresh",
      title: "刷新工作区数据",
      subtitle: "重新拉取最新项目列表、任务与引擎状态",
      category: "操作",
      icon: <RefreshCw className="w-4 h-4 text-[#34C759]" />,
      action: () => {
        onRefresh();
        onClose();
      },
    },
    {
      id: "act-reveal",
      title: "在 Finder 中打开工作目录",
      subtitle: "定位当前本地项目文件存储目录",
      category: "操作",
      icon: <FolderOpen className="w-4 h-4 text-[#8E8E93]" />,
      action: () => {
        onRevealWorkDir();
        onClose();
      },
    },
    {
      id: "act-theme",
      title: isDarkMode ? "切换至浅色模式" : "切换至深色模式",
      subtitle: "切换工作台浅色或深色外观",
      category: "系统",
      icon: isDarkMode ? (
        <Sun className="w-4 h-4 text-[#FF9500]" />
      ) : (
        <Moon className="w-4 h-4 text-[#5856D6]" />
      ),
      action: () => {
        onToggleTheme();
        onClose();
      },
    },
  ];

  const qTrim = query.trim().toLowerCase();
  const matchedProjects = qTrim
    ? projects.filter(
        (p) =>
          p.title.toLowerCase().includes(qTrim) ||
          p.project_id.toLowerCase().includes(qTrim) ||
          solutionLabel(p.solution).toLowerCase().includes(qTrim),
      )
    : projects;

  const projectItems: CommandItem[] = matchedProjects.slice(0, 6).map((p) => ({
    id: `proj-${p.project_id}`,
    title: p.title,
    subtitle: `${solutionLabel(p.solution)} · ${languagePairBadge(p.source_lang, p.target_lang)} · ${p.completed_stages}/${p.total_stages} 阶段`,
    category: "项目",
    icon: <Film className="w-4 h-4 text-[#007AFF]" />,
    action: () => {
      onSelectProject(p.project_id);
      onClose();
    },
  }));

  const allItems = [...projectItems, ...baseItems];

  const filtered = allItems.filter((item) => {
    if (!qTrim) return true;
    return (
      item.title.toLowerCase().includes(qTrim) ||
      (item.subtitle && item.subtitle.toLowerCase().includes(qTrim)) ||
      item.category.toLowerCase().includes(qTrim)
    );
  });

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIndex((prev) => (prev + 1) % Math.max(1, filtered.length));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIndex((prev) => (prev - 1 + filtered.length) % Math.max(1, filtered.length));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (filtered[selectedIndex]) {
        filtered[selectedIndex].action();
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    }
  };

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/30 backdrop-blur-md flex items-start justify-center pt-20 px-4 apple-fade select-none"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl bg-white dark:bg-[#1C1C1E] rounded-2xl border border-black/[0.08] dark:border-white/[0.1] shadow-[0_20px_60px_rgba(0,0,0,0.25)] overflow-hidden flex flex-col"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        <div className="flex items-center px-4 py-3.5 border-b border-black/[0.06] dark:border-white/[0.08] gap-3">
          <Search className="w-4 h-4 text-[#86868B] shrink-0" />
          <input
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            placeholder="搜索项目名称、导航页面或快捷指令..."
            autoFocus
            className="flex-1 bg-transparent text-sm text-[#1D1D1F] dark:text-white placeholder-[#86868B] outline-none"
          />
          {query ? (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="p-1 rounded-full text-[#86868B] hover:text-[#1D1D1F] dark:hover:text-white cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          ) : (
            <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-black/[0.05] dark:bg-white/[0.1] text-[#86868B]">
              ESC
            </span>
          )}
        </div>

        <div className="max-h-[380px] overflow-y-auto p-2 space-y-1">
          {filtered.length === 0 ? (
            <div className="py-12 text-center text-xs text-[#86868B]">
              未找到匹配的项目、页面或操作指令
            </div>
          ) : (
            filtered.map((item, idx) => {
              const active = idx === selectedIndex;
              return (
                <div
                  key={item.id}
                  onClick={item.action}
                  onMouseEnter={() => setSelectedIndex(idx)}
                  className={`flex items-center justify-between px-3.5 py-2.5 rounded-xl cursor-pointer transition ${
                    active
                      ? "bg-[#007AFF] text-white shadow-xs"
                      : "hover:bg-black/[0.04] dark:hover:bg-white/[0.04] text-[#1D1D1F] dark:text-[#E5E5EA]"
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div
                      className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${
                        active
                          ? "bg-white/20 text-white"
                          : "bg-black/[0.04] dark:bg-white/[0.06]"
                      }`}
                    >
                      {item.icon}
                    </div>
                    <div className="min-w-0">
                      <div className="text-xs font-semibold truncate">{item.title}</div>
                      {item.subtitle && (
                        <div
                          className={`text-[11px] truncate mt-0.5 ${
                            active ? "text-white/80" : "text-[#6E6E73] dark:text-[#AEAEB2]"
                          }`}
                        >
                          {item.subtitle}
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0 ml-3">
                    <span
                      className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${
                        active
                          ? "bg-white/20 text-white"
                          : "bg-black/[0.04] dark:bg-white/[0.06] text-[#6E6E73] dark:text-[#AEAEB2]"
                      }`}
                    >
                      {item.category}
                    </span>
                    {active && <span className="text-[11px] font-bold">↵</span>}
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className="px-4 py-2 border-t border-black/[0.05] dark:border-white/[0.06] bg-[#FBFBFD] dark:bg-[#18181A] text-[11px] text-[#6E6E73] dark:text-[#AEAEB2] flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span>↑↓ 选择</span>
            <span>↵ 执行</span>
            <span>ESC 关闭</span>
          </div>
          <span>快捷指令面板 · ⌘K</span>
        </div>
      </div>
    </div>
  );
}
