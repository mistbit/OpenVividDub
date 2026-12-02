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

        const badgeStyles = (() => {
          switch (st.status) {
            case "completed":
              return {
                bg: "var(--success-soft)",
                fg: "var(--success)",
                border: "transparent",
                Icon: Check,
              };
            case "running":
              return {
                bg: "var(--accent-soft)",
                fg: "var(--accent)",
                border: "var(--accent)",
                Icon: Loader2,
              };
            case "stale":
              return {
                bg: "var(--warning-soft)",
                fg: "var(--warning)",
                border: "rgba(234, 134, 0, 0.32)",
                Icon: RefreshCw,
              };
            case "failed":
              return {
                bg: "var(--danger-soft)",
                fg: "var(--danger)",
                border: "var(--danger)",
                Icon: AlertCircle,
              };
            case "skipped":
              return {
                bg: "var(--bg-subtle)",
                fg: "var(--text-tertiary)",
                border: "transparent",
                Icon: Minus,
              };
            default:
              return {
                bg: "var(--bg-surface)",
                fg: "var(--text-secondary)",
                border: "var(--border-subtle)",
                Icon: Clock,
              };
          }
        })();

        const Icon = badgeStyles.Icon;

        return (
          <div key={st.stage_id} className="flex shrink-0 items-center gap-1.5">
            {showBranchDivider && (
              <div
                className="mx-0.5 h-3.5 w-px"
                style={{ background: "var(--border-strong)" }}
                title="画面硬字幕处理分支"
              />
            )}
            <button
              type="button"
              onClick={() => onSelectStage?.(st.stage_id)}
              title={`${st.label}${st.summary ? ` · ${st.summary}` : ""}${
                st.elapsed_sec != null ? ` · 耗时 ${formatDurationCompact(st.elapsed_sec)}` : ""
              }`}
              className="group flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[12px] font-medium transition hover:opacity-85"
              style={{
                background: badgeStyles.bg,
                color: badgeStyles.fg,
                border: `1px solid ${badgeStyles.border}`,
              }}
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
