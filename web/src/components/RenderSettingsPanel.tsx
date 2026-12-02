import { FolderOpen, Loader2, Sparkles } from "lucide-react";
import type { SubtitleStyle } from "../api/types";
import { SegmentedControl } from "./SegmentedControl";

interface RenderSettingsPanelProps {
  style: SubtitleStyle;
  bilingual: boolean;
  boxBackdrop: boolean;
  burnSubtitles: boolean;
  videoBitrate: string;
  finalVideoPath?: string | null;
  isBusy: boolean;
  saving: boolean;
  onChange: (patch: {
    style?: SubtitleStyle;
    bilingual?: boolean;
    boxBackdrop?: boolean;
    burnSubtitles?: boolean;
    videoBitrate?: string;
  }) => void;
  onSaveAndRerender: () => Promise<void>;
  onRevealOutput: () => void;
}

export function RenderSettingsPanel({
  style,
  bilingual,
  boxBackdrop,
  burnSubtitles,
  videoBitrate,
  finalVideoPath,
  isBusy,
  saving,
  onChange,
  onSaveAndRerender,
  onRevealOutput,
}: RenderSettingsPanelProps) {
  const bitratePreset =
    !videoBitrate || videoBitrate === ""
      ? "auto"
      : videoBitrate === "2500k"
        ? "2500k"
        : videoBitrate === "5500k"
          ? "5500k"
          : "custom";

  return (
    <div className="apple-card space-y-5 rounded-2xl p-5">
      <div>
        <h3 className="text-[15px] font-semibold tracking-tight">字幕排版与视频导出</h3>
        <p className="mt-0.5 text-[12.5px]" style={{ color: "var(--text-secondary)" }}>
          调整参数时左侧视频预览区实时响应效果；重新渲染仅重跑 08 阶段，复用已擦除底片与配音
        </p>
      </div>

      {/* Quick Switches */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        {(
          [
            {
              key: "burn",
              label: "烧录硬字幕",
              desc: "将 ASS 样式压入成片画面",
              checked: burnSubtitles,
              toggle: (v: boolean) => onChange({ burnSubtitles: v }),
            },
            {
              key: "bilingual",
              label: "中英双语字幕",
              desc: "主行英文 + 次行中文对照",
              checked: bilingual,
              toggle: (v: boolean) => onChange({ bilingual: v }),
            },
            {
              key: "backdrop",
              label: "半透明底框",
              desc: "复杂图文场景大幅提升可读性",
              checked: boxBackdrop,
              toggle: (v: boolean) => onChange({ boxBackdrop: v }),
            },
          ] as const
        ).map((item) => (
          <label
            key={item.key}
            className="flex cursor-pointer flex-col justify-between rounded-2xl p-3.5 transition select-none"
            style={{
              background: item.checked ? "var(--accent-soft)" : "var(--bg-canvas)",
              border: `1.5px solid ${item.checked ? "var(--accent)" : "var(--border-subtle)"}`,
            }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-semibold">{item.label}</span>
              <input
                type="checkbox"
                checked={item.checked}
                onChange={(e) => item.toggle(e.target.checked)}
                className="accent-[var(--accent)]"
              />
            </div>
            <span className="mt-1 text-[11.5px]" style={{ color: "var(--text-secondary)" }}>
              {item.desc}
            </span>
          </label>
        ))}
      </div>

      {/* Sliders */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div
          className="rounded-2xl p-4"
          style={{ background: "var(--bg-canvas)", border: "1px solid var(--border-subtle)" }}
        >
          <div className="mb-2 flex items-center justify-between text-[12.5px]">
            <span className="font-medium">字号基准（1080p 自适应缩放）</span>
            <span className="tabular-nums font-semibold" style={{ color: "var(--accent)" }}>
              {style.font_size_1080p} px
            </span>
          </div>
          <input
            type="range"
            min={36}
            max={76}
            step={2}
            value={style.font_size_1080p}
            onChange={(e) =>
              onChange({
                style: { ...style, font_size_1080p: Number(e.target.value) },
              })
            }
            className="w-full cursor-pointer accent-[var(--accent)]"
          />
        </div>

        <div
          className="rounded-2xl p-4"
          style={{ background: "var(--bg-canvas)", border: "1px solid var(--border-subtle)" }}
        >
          <div className="mb-2 flex items-center justify-between text-[12.5px]">
            <span className="font-medium">底部安全边距</span>
            <span className="tabular-nums font-semibold" style={{ color: "var(--accent)" }}>
              {Math.round(style.margin_v_ratio * 100)}%
            </span>
          </div>
          <input
            type="range"
            min={3}
            max={22}
            step={1}
            value={Math.round(style.margin_v_ratio * 100)}
            onChange={(e) =>
              onChange({
                style: { ...style, margin_v_ratio: Number(e.target.value) / 100 },
              })
            }
            className="w-full cursor-pointer accent-[var(--accent)]"
          />
        </div>
      </div>

      {/* Bitrate Policy (TODO-05 Source-Aware Default) */}
      <div
        className="space-y-2.5 rounded-2xl p-4"
        style={{ background: "var(--bg-canvas)", border: "1px solid var(--border-subtle)" }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[13px] font-medium">视频编码码率策略</div>
            <div className="text-[11.5px]" style={{ color: "var(--text-tertiary)" }}>
              默认「智能感知源码率」防止科普低码率视频成片体积膨胀
            </div>
          </div>
          <SegmentedControl
            size="sm"
            value={bitratePreset}
            onChange={(v) => {
              if (v === "auto") onChange({ videoBitrate: "" });
              else if (v === "2500k" || v === "5500k") onChange({ videoBitrate: v });
              else onChange({ videoBitrate: videoBitrate || "3500k" });
            }}
            options={[
              { value: "auto", label: "智能感知" },
              { value: "2500k", label: "紧凑 2.5M" },
              { value: "5500k", label: "高清 5.5M" },
              { value: "custom", label: "自定义" },
            ]}
          />
        </div>
        {bitratePreset === "custom" && (
          <input
            type="text"
            value={videoBitrate}
            onChange={(e) => onChange({ videoBitrate: e.target.value })}
            placeholder="例如 3200k 或 8M"
            className="apple-input w-48 rounded-xl px-3 py-1.5 text-[12.5px]"
          />
        )}
      </div>

      {/* Actions */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 pt-3"
        style={{ borderTop: "1px solid var(--border-subtle)" }}
      >
        {finalVideoPath ? (
          <button
            type="button"
            onClick={onRevealOutput}
            className="flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-2 text-[13px] font-medium transition"
            style={{
              background: "var(--bg-subtle)",
              color: "var(--text-primary)",
            }}
          >
            <FolderOpen className="h-4 w-4" />
            <span>在 Finder 中查看成片</span>
          </button>
        ) : (
          <span className="text-[12px]" style={{ color: "var(--text-tertiary)" }}>
            成片渲染后可在此直接定位导出文件
          </span>
        )}

        <button
          type="button"
          disabled={isBusy || saving}
          onClick={() => void onSaveAndRerender()}
          className="flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-2 text-[13px] font-medium text-white transition active:scale-[0.98] disabled:opacity-50"
          style={{
            background: "var(--accent)",
            boxShadow: "0 2px 8px rgba(0, 113, 227, 0.28)",
          }}
        >
          {saving ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Sparkles className="h-4 w-4" />
          )}
          <span>应用样式并重新渲染</span>
        </button>
      </div>
    </div>
  );
}
