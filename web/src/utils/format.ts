import type { ContentCategory, JobKind, SolutionMode, StageId } from "../api/types";

export function formatTimecode(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenths}`;
}

export function formatDurationCompact(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec) || sec <= 0) return "—";
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return s > 0 ? `${m}m ${s}s` : `${m}m`;
}

export function formatCostCny(cost: number | null | undefined): string {
  if (!cost || cost <= 0) return "¥0.00";
  if (cost < 0.01) return `¥${cost.toFixed(4)}`;
  return `¥${cost.toFixed(2)}`;
}

export function formatRelativeTime(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) return "刚刚";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前`;
  const d = new Date(ts);
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(
    d.getMinutes(),
  ).padStart(2, "0")}`;
}

export function solutionLabel(mode: SolutionMode): string {
  return {
    full: "全本地化",
    dub: "仅配音",
    sub: "仅字幕",
  }[mode];
}

export function categoryLabel(cat: ContentCategory): string {
  return {
    knowledge: "知识科普",
    drama: "竖屏短剧",
    mixed: "综合",
  }[cat];
}

export function formatDateTime(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const d = new Date(ts);
  const y = d.getFullYear();
  const mo = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  const h = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  return `${y}-${mo}-${day} ${h}:${mi}`;
}

const STAGE_LABELS: Record<StageId, string> = {
  "01_ingest": "视频解析",
  "02_separate": "音轨分离",
  "03_transcribe": "语音转写",
  "04_translate": "剧本翻译",
  "05_dub": "克隆配音",
  "06_mix": "混音对齐",
  "07a_detect_subs": "字幕检测",
  "07b_erase": "字幕擦除",
  "08_render": "成片压制",
};

export function stageLabel(stage: string | null | undefined): string {
  if (!stage) return "准备中";
  return STAGE_LABELS[stage as StageId] ?? stage;
}

const LANGUAGE_LABELS: Record<string, string> = {
  zh: "中文",
  en: "英文",
};

export function languageLabel(code: string | null | undefined): string {
  const raw = (code ?? "").trim().toLowerCase().replace(/_/g, "-");
  if (!raw) return "未知";
  const primary = raw.split("-")[0];
  return LANGUAGE_LABELS[raw] ?? LANGUAGE_LABELS[primary] ?? raw.toUpperCase();
}

export function languagePairBadge(
  src: string | null | undefined,
  tgt: string | null | undefined,
): string {
  const s = (src || "zh").trim().split(/[-_]/)[0].toUpperCase();
  const t = (tgt || "en").trim().split(/[-_]/)[0].toUpperCase();
  return `${s} → ${t}`;
}

export function jobKindLabel(kind: JobKind): string {
  return {
    run_pipeline: "流水线处理",
    fetch_and_run: "下载并处理",
    retranslate: "重新翻译",
    redub_segments: "局部重配音",
    remix_and_render: "混音与渲染",
    rerender: "重新渲染成片",
  }[kind];
}
