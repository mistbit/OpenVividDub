import {
  AlertCircle,
  Check,
  Clock,
  Loader2,
  Minus,
  RefreshCw,
} from "lucide-react";
import type { StageId, StageStatus } from "../api/types";
import { formatDurationCompact } from "../utils/format";

interface PipelineStepperProps {
  stages: StageStatus[];
  onSelectStage?: (stageId: StageId) => void;
}

const SHORT_STAGE_LABELS: Record<StageId, string> = {
  "01_ingest": "准备",
  "02_separate": "分离",
  "03_transcribe": "转写",
  "04_translate": "翻译",
  "05_dub": "配音",
  "06_mix": "混音",
  "07a_detect_subs": "检字",
  "07b_erase": "擦除",
  "08_render": "渲染",
};

export function PipelineStepper({ stages, onSelectStage }: PipelineStepperProps) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {stages.map((st, idx) => {
        const prev = idx > 0 ? stages[idx - 1] : null;
        const showBranchDivider = prev && prev.branch !== st.branch && st.branch === "video";

        const badge = (() => {
          switch (st.status) {
            case "completed":
              return {
                className:
                  "bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759] border-transparent",
                Icon: Check,
              };
            case "running":
              return {
                className:
                  "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF] border-[#007AFF]/40",
                Icon: Loader2,
              };
            case "stale":
              return {
                className:
                  "bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340] border-[#FF9500]/35",
                Icon: RefreshCw,
              };
            case "failed":
              return {
                className:
                  "bg-[#FFEBF0] text-[#FA2D55] dark:bg-[#FA2D55]/20 dark:text-[#FF453A] border-[#FA2D55]/45",
                Icon: AlertCircle,
              };
            case "skipped":
              return {
                className:
                  "bg-black/[0.04] dark:bg-white/[0.06] text-[#86868B] dark:text-[#8E8E93] border-transparent",
                Icon: Minus,
              };
            default:
              return {
                className:
                  "apple-subcard text-[#6E6E73] dark:text-[#AEAEB2]",
                Icon: Clock,
              };
          }
        })();

        const Icon = badge.Icon;

        return (
          <div key={st.stage_id} className="flex shrink-0 items-center gap-1.5">
            {showBranchDivider && (
              <div
                className="mx-0.5 h-3.5 w-px bg-black/[0.12] dark:bg-white/[0.15]"
                title="画面硬字幕处理分支"
              />
            )}
            <button
              type="button"
              onClick={() => onSelectStage?.(st.stage_id)}
              title={`${st.label}${st.summary ? ` · ${st.summary}` : ""}${
                st.elapsed_sec != null ? ` · 耗时 ${formatDurationCompact(st.elapsed_sec)}` : ""
              }`}
              className={`group flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-xs font-semibold transition hover:opacity-85 ${badge.className}`}
            >
              <Icon
                className={`h-3 w-3 shrink-0 ${st.status === "running" ? "animate-spin" : ""}`}
                strokeWidth={2.3}
              />
              <span>{SHORT_STAGE_LABELS[st.stage_id] ?? st.label}</span>
              {st.status === "stale" && (
                <span className="text-[10.5px] font-semibold">· 待更新</span>
              )}
            </button>
          </div>
        );
      })}
    </div>
  );
}
