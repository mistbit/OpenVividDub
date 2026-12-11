import {
  CheckCircle2,
  Copy,
  Cpu,
  FolderOpen,
  HardDrive,
  KeyRound,
  Mic,
  Sparkles,
  Wrench,
} from "lucide-react";
import type { SystemInfo } from "../api/types";
import { PageHeader } from "../components/shared/PageHeader";

interface SystemPageProps {
  systemInfo?: SystemInfo;
  loading: boolean;
  onRevealWorkDir: () => void;
  onCopyPath: (path: string) => void;
}

const PROVIDER_GROUP_LABELS: Record<string, string> = {
  separator: "人声 / 伴奏分离 (02_separate)",
  asr: "语音转写与声纹 (03_transcribe)",
  translate: "大模型字幕翻译 (04_translate)",
  dub: "音色克隆配音 (05_dub)",
  detect_subs: "硬字幕区域检测 (07a_detect_subs)",
  erase: "视频修复擦除 (07b_erase)",
};

const DEFAULT_KEY_FOR_GROUP: Record<string, string> = {
  separator: "separator",
  asr: "asr",
  translate: "translate",
  dub: "dub",
  detect_subs: "detect_subs",
  erase: "erase",
};

export function SystemPage({
  systemInfo,
  loading,
  onRevealWorkDir,
  onCopyPath,
}: SystemPageProps) {
  if (loading && !systemInfo) {
    return (
      <div className="space-y-5">
        <div className="h-7 w-48 rounded-xl apple-skeleton" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="apple-card rounded-2xl p-5 h-28 apple-skeleton" />
          ))}
        </div>
        <div className="apple-card rounded-2xl h-64 apple-skeleton" />
      </div>
    );
  }

  return (
    <div className="space-y-6 apple-fade">
      <PageHeader
        title="本地引擎与环境"
        description="本机媒体工具链、大模型翻译接入凭据、语音克隆模型与全链路 Provider 注册矩阵"
        actions={
          <button
            type="button"
            disabled={!systemInfo?.work_dir}
            onClick={onRevealWorkDir}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-white dark:bg-[#2C2C2E] border border-black/[0.08] dark:border-white/[0.08] hover:bg-black/[0.03] dark:hover:bg-white/[0.08] text-xs font-semibold text-[#1D1D1F] dark:text-white transition cursor-pointer shadow-2xs disabled:opacity-40"
          >
            <FolderOpen className="w-3.5 h-3.5 text-[#007AFF]" />
            <span>在 Finder 打开工作目录</span>
          </button>
        }
      />

      {/* Row 1: 4 Environment Health Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="apple-card rounded-2xl p-5 space-y-2">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>运行平台</span>
            <Cpu className="w-4 h-4 text-[#007AFF]" />
          </div>
          <div className="text-2xl font-bold text-[#1D1D1F] dark:text-white">
            {systemInfo?.platform === "darwin" ? "macOS" : systemInfo?.platform || "—"}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
            Apple Silicon 本地统一内存加速
          </div>
        </div>

        <div className="apple-card rounded-2xl p-5 space-y-2">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>FFmpeg 媒体引擎</span>
            <Wrench className="w-4 h-4 text-[#34C759]" />
          </div>
          <div
            className={`text-2xl font-bold ${
              systemInfo?.ffmpeg_ready
                ? "text-[#248A3D] dark:text-[#34C759]"
                : "text-[#FA2D55]"
            }`}
          >
            {systemInfo?.ffmpeg_ready ? "已就绪" : "未检测到"}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
            负责音视频抽离、响度匹配与封装
          </div>
        </div>

        <div className="apple-card rounded-2xl p-5 space-y-2">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>LLM 翻译 API</span>
            <Sparkles className="w-4 h-4 text-[#5856D6]" />
          </div>
          <div
            className={`text-2xl font-bold ${
              systemInfo?.llm_configured
                ? "text-[#007AFF] dark:text-[#409CFF]"
                : "text-[#B25000] dark:text-[#FFB340]"
            }`}
          >
            {systemInfo?.llm_configured ? "已配置" : "未配置"}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] font-mono truncate">
            默认模型：{systemInfo?.defaults.translate_model || "deepseek-chat"}
          </div>
        </div>

        <div className="apple-card rounded-2xl p-5 space-y-2">
          <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>HuggingFace Token</span>
            <KeyRound className="w-4 h-4 text-[#FF9500]" />
          </div>
          <div
            className={`text-2xl font-bold ${
              systemInfo?.hf_token_configured
                ? "text-[#248A3D] dark:text-[#34C759]"
                : "text-[#6E6E73] dark:text-[#AEAEB2]"
            }`}
          >
            {systemInfo?.hf_token_configured ? "已配置" : "未配置"}
          </div>
          <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
            用于 Pyannote 说话人声纹聚类
          </div>
        </div>
      </div>

      {/* Workspace Storage Card */}
      <div className="apple-card rounded-2xl p-6 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-[#007AFF]" />
            <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white">工作区存储路径</h2>
          </div>
          <span className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
            所有项目中间产物、参考音色与成片均保存在此目录
          </span>
        </div>

        <div className="apple-subcard rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <code className="text-xs font-mono text-[#1D1D1F] dark:text-[#E5E5EA] break-all">
            {systemInfo?.work_dir || "—"}
          </code>
          {systemInfo?.work_dir && (
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => onCopyPath(systemInfo.work_dir)}
                className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold bg-white dark:bg-[#2C2C2E] border border-black/[0.08] dark:border-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.03] dark:hover:bg-white/[0.08] transition cursor-pointer"
              >
                <Copy className="w-3 h-3" />
                <span>复制路径</span>
              </button>
              <button
                type="button"
                onClick={onRevealWorkDir}
                className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF] hover:opacity-85 transition cursor-pointer"
              >
                <FolderOpen className="w-3 h-3" />
                <span>Finder 打开</span>
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Dubbing Providers Comparison */}
      {systemInfo?.dub_providers && systemInfo.dub_providers.length > 0 && (
        <div className="apple-card rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Mic className="w-4 h-4 text-[#5856D6] dark:text-[#7D7AFF]" />
            <div>
              <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white">
                音色克隆配音引擎选项
              </h2>
              <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5">
                新建项目时可在高级选项中切换，默认使用系统推荐引擎
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {systemInfo.dub_providers.map((opt) => {
              const isDefault = systemInfo.defaults.dub === opt.id;
              return (
                <div
                  key={opt.id}
                  className={`rounded-2xl p-4 border space-y-2 ${
                    isDefault
                      ? "bg-[#EAF4FF]/60 dark:bg-[#007AFF]/10 border-[#007AFF]/40"
                      : "apple-subcard"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-bold text-[#1D1D1F] dark:text-white">
                      {opt.label}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {isDefault && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]">
                          <CheckCircle2 className="w-3 h-3" />
                          默认
                        </span>
                      )}
                      {opt.requires_clean_vocals && (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]">
                          需纯净人声
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="font-mono text-[11px] text-[#86868B] dark:text-[#8E8E93]">
                    provider_id: {opt.id}
                  </div>
                  {opt.description && (
                    <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] leading-relaxed">
                      {opt.description}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Provider Capabilities Matrix */}
      {systemInfo && (
        <div className="apple-card rounded-2xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-bold text-[#1D1D1F] dark:text-white">
              本地流水线能力矩阵
            </h2>
            <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5">
              各阶段已注册的本地与云端适配器，蓝色高亮为当前默认激活配置
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {Object.entries(systemInfo.providers).map(([group, list]) => {
              const defaultKey = DEFAULT_KEY_FOR_GROUP[group];
              const activeDefault = defaultKey ? systemInfo.defaults[defaultKey] : undefined;

              return (
                <div key={group} className="apple-subcard rounded-2xl p-4 space-y-2.5">
                  <div className="text-xs font-bold text-[#1D1D1F] dark:text-white">
                    {PROVIDER_GROUP_LABELS[group] || group}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {list.map((name) => {
                      const isDef = name === activeDefault;
                      return (
                        <span
                          key={name}
                          className={`px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold ${
                            isDef
                              ? "bg-[#007AFF] text-white shadow-2xs"
                              : "bg-white dark:bg-[#2C2C2E] text-[#6E6E73] dark:text-[#AEAEB2] border border-black/[0.06] dark:border-white/[0.08]"
                          }`}
                        >
                          {name}
                          {isDef ? " · 默认" : ""}
                        </span>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
