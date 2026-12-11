import { Captions, FolderOpen, Loader2, Sparkles } from "lucide-react";
import type { SubtitleStyle } from "../api/types";
import { SegmentedControl } from "./SegmentedControl";

interface RenderSettingsPanelProps {
  style: SubtitleStyle;
  bilingual: boolean;
  boxBackdrop: boolean;
  burnSubtitles: boolean;
  videoBitrate: string;
  finalVideoPath?: string | null;
  srtPath?: string | null;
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
  onRevealSrt?: () => void;
}

export function RenderSettingsPanel({
  style,
  bilingual,
  boxBackdrop,
  burnSubtitles,
  videoBitrate,
  finalVideoPath,
  srtPath,
  isBusy,
  saving,
  onChange,
  onSaveAndRerender,
  onRevealOutput,
  onRevealSrt,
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
    <div className="apple-card space-y-5 rounded-2xl p-6">
      <div>
        <h3 className="text-base font-bold text-[#1D1D1F] dark:text-white">字幕排版与视频导出</h3>
        <p className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
          调整参数时左侧视频预览区实时响应效果；重新渲染仅重跑 08 阶段，复用已擦除底片与配音
        </p>
      </div>

      {/* Subtitle Output Mode */}
      <div className="apple-subcard space-y-2.5 rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-[13px] font-bold text-[#1D1D1F] dark:text-white">字幕输出方式</div>
            <div className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
              {burnSubtitles
                ? "将 ASS 样式压入成片画面，并同步导出 .srt / .ass 字幕文件"
                : "不压入画面、视频流无损直通，仅独立输出 .srt / .ass 字幕文件"}
            </div>
          </div>
          <SegmentedControl
            size="sm"
            value={burnSubtitles ? "burn" : "external"}
            onChange={(v) => onChange({ burnSubtitles: v === "burn" })}
            options={[
              { value: "external", label: "仅外挂字幕" },
              { value: "burn", label: "烧录硬字幕" },
            ]}
          />
        </div>
      </div>

      {/* Subtitle Style Switches */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {(
          [
            {
              key: "bilingual",
              label: "双语字幕",
              desc: "主行译文 + 次行原文对照（外挂与硬字幕均生效）",
              checked: bilingual,
              disabled: false,
              toggle: (v: boolean) => onChange({ bilingual: v }),
            },
            {
              key: "backdrop",
              label: "半透明底框",
              desc: burnSubtitles
                ? "复杂图文场景大幅提升硬字幕可读性"
                : "仅在「烧录硬字幕」模式下生效",
              checked: burnSubtitles && boxBackdrop,
              disabled: !burnSubtitles,
              toggle: (v: boolean) => onChange({ boxBackdrop: v }),
            },
          ] as const
        ).map((item) => (
          <label
            key={item.key}
            className={`flex flex-col justify-between rounded-2xl p-4 transition select-none border ${
              item.disabled ? "cursor-not-allowed opacity-55" : "cursor-pointer"
            } ${
              item.checked
                ? "bg-[#EAF4FF] dark:bg-[#007AFF]/15 border-[#007AFF]"
                : "apple-subcard"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-bold text-[#1D1D1F] dark:text-white">
                {item.label}
              </span>
              <input
                type="checkbox"
                checked={item.checked}
                disabled={item.disabled}
                onChange={(e) => item.toggle(e.target.checked)}
                className="accent-[#007AFF]"
              />
            </div>
            <span className="mt-1.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">{item.desc}</span>
          </label>
        ))}
      </div>

      {/* Sliders */}
      <div className="space-y-2">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="apple-subcard rounded-2xl p-4">
            <div className="mb-2.5 flex items-center justify-between text-xs">
              <span className="font-semibold text-[#1D1D1F] dark:text-white">
                字号基准（1080p 自适应缩放）
              </span>
              <span className="tabular-nums font-bold text-[#007AFF] dark:text-[#409CFF]">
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
              className="w-full cursor-pointer accent-[#007AFF]"
            />
          </div>

          <div className="apple-subcard rounded-2xl p-4">
            <div className="mb-2.5 flex items-center justify-between text-xs">
              <span className="font-semibold text-[#1D1D1F] dark:text-white">底部安全边距</span>
              <span className="tabular-nums font-bold text-[#007AFF] dark:text-[#409CFF]">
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
              className="w-full cursor-pointer accent-[#007AFF]"
            />
          </div>
        </div>
        {!burnSubtitles && (
          <p className="px-1 text-[11px] text-[#6E6E73] dark:text-[#AEAEB2]">
            当前为仅外挂字幕模式：字号与边距会写入导出的 .ass 字幕并作用于左侧预览；.srt
            为纯文本格式由播放器控制样式
          </p>
        )}
      </div>

      {/* Bitrate Policy */}
      <div
        className={`apple-subcard space-y-3 rounded-2xl p-4 transition ${
          burnSubtitles ? "" : "opacity-60"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[13px] font-bold text-[#1D1D1F] dark:text-white">
              视频编码码率策略
            </div>
            <div className="mt-0.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
              {burnSubtitles
                ? "默认「智能感知源码率」防止科普低码率视频成片体积膨胀"
                : "仅外挂字幕模式下视频流直接无损拷贝（-c:v copy），无需重新编码"}
            </div>
          </div>
          <SegmentedControl
            size="sm"
            value={bitratePreset}
            onChange={(v) => {
              if (!burnSubtitles) return;
              if (v === "auto") onChange({ videoBitrate: "" });
              else if (v === "2500k" || v === "5500k") onChange({ videoBitrate: v });
              else onChange({ videoBitrate: videoBitrate || "3500k" });
            }}
            options={[
              { value: "auto", label: "智能感知", disabled: !burnSubtitles },
              { value: "2500k", label: "紧凑 2.5M", disabled: !burnSubtitles },
              { value: "5500k", label: "高清 5.5M", disabled: !burnSubtitles },
              { value: "custom", label: "自定义", disabled: !burnSubtitles },
            ]}
          />
        </div>
        {burnSubtitles && bitratePreset === "custom" && (
          <input
            type="text"
            value={videoBitrate}
            onChange={(e) => onChange({ videoBitrate: e.target.value })}
            placeholder="例如 3200k 或 8M"
            className="apple-input w-48 rounded-xl px-3 py-1.5 text-xs outline-none focus:ring-2 focus:ring-[#007AFF]/30"
          />
        )}
      </div>

      {/* Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-black/[0.05] dark:border-white/[0.06]">
        <div className="flex flex-wrap items-center gap-2">
          {finalVideoPath ? (
            <button
              type="button"
              onClick={onRevealOutput}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition"
            >
              <FolderOpen className="h-3.5 w-3.5" />
              <span>查看成片</span>
            </button>
          ) : (
            <span className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
              成片渲染后可在此直接定位导出文件
            </span>
          )}
          {srtPath && onRevealSrt && (
            <button
              type="button"
              onClick={onRevealSrt}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition"
            >
              <Captions className="h-3.5 w-3.5" />
              <span>查看 SRT 字幕</span>
            </button>
          )}
        </div>

        <button
          type="button"
          disabled={isBusy || saving}
          onClick={() => void onSaveAndRerender()}
          className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#007AFF] hover:bg-[#0062CC] px-5 py-2 text-xs font-semibold text-white transition active:scale-[0.98] disabled:opacity-50 shadow-xs"
        >
          {saving ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Sparkles className="h-3.5 w-3.5" />
          )}
          <span>保存并重新渲染</span>
        </button>
      </div>
    </div>
  );
}
