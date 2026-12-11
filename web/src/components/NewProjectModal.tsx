import {
  AlertTriangle,
  ArrowLeftRight,
  Check,
  ChevronDown,
  ChevronUp,
  Film,
  FolderOpen,
  Globe,
  Link2,
  Loader2,
  Plus,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { type DragEvent, useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  ContentCategory,
  ProjectConfig,
  ProviderOption,
  SniffResult,
  SolutionMode,
  SystemInfo,
} from "../api/types";
import { useAppStore } from "../store/useAppStore";
import { formatDurationCompact } from "../utils/format";
import { SegmentedControl } from "./SegmentedControl";

interface NewProjectModalProps {
  open: boolean;
  systemInfo?: SystemInfo;
  onClose: () => void;
  onCreated: (projectId: string) => void;
}

interface GlossaryRow {
  src: string;
  tgt: string;
}

const LANGUAGE_OPTIONS = [
  { value: "zh", label: "中文" },
  { value: "en", label: "英文" },
] as const;

const FALLBACK_DUB_OPTIONS: ProviderOption[] = [
  {
    id: "qwen3_mlx",
    label: "标准均衡 (Qwen3 · 推荐)",
    description:
      "Qwen3-TTS 1.7B (x-vector) · 默认推荐：中英双语发音自然、稳定抗底噪，支持跨语种音色克隆，适配绝大多数视频。",
    recommended: true,
    requires_clean_vocals: false,
  },
  {
    id: "qwen3_mlx_icl",
    label: "高相似克隆 (Qwen3 ICL)",
    description:
      "Qwen3-TTS 1.7B (ICL) · 共用 1.7B 权重，声纹更贴近原声，但速度较慢、略带口音，且依赖纯净人声分离。",
    recommended: false,
    requires_clean_vocals: true,
  },
];

export function NewProjectModal({
  open,
  systemInfo,
  onClose,
  onCreated,
}: NewProjectModalProps) {
  const pushToast = useAppStore((s) => s.pushToast);

  const [sourceMode, setSourceMode] = useState<"local" | "remote">("local");
  const [title, setTitle] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  // Remote fetch / sniff state
  const [remoteUrl, setRemoteUrl] = useState("");
  const [cookieMode, setCookieMode] = useState<"auto" | "none" | "custom">("auto");
  const [customCookie, setCustomCookie] = useState("");
  const [sniffing, setSniffing] = useState(false);
  const [sniffResult, setSniffResult] = useState<SniffResult | null>(null);
  const [sniffError, setSniffError] = useState<string | null>(null);
  const [fetchPart, setFetchPart] = useState<number>(1);
  const [fetchQuality, setFetchQuality] = useState<string>("best");
  const [fetchCodec, setFetchCodec] = useState<"auto" | "avc" | "hevc" | "av1">("auto");

  // Pipeline configuration
  const [sourceLang, setSourceLang] = useState("zh");
  const [targetLang, setTargetLang] = useState("en");
  const [solution, setSolution] = useState<SolutionMode>("full");
  const [burnSubtitles, setBurnSubtitles] = useState(false);
  const [eraseHardsubs, setEraseHardsubs] = useState(true);
  const [eraseWatermark, setEraseWatermark] = useState(false);
  const [watermarkProvider, setWatermarkProvider] = useState("");
  const [watermarkBox, setWatermarkBox] = useState("");
  const [bilingual, setBilingual] = useState(false);
  const [boxBackdrop, setBoxBackdrop] = useState(false);
  const [category, setCategory] = useState<ContentCategory>("knowledge");
  const [skipSeparate, setSkipSeparate] = useState(false);
  const [pauseAfterTranslate, setPauseAfterTranslate] = useState(true);
  const [diarize, setDiarize] = useState(true);
  const [glossaryRows, setGlossaryRows] = useState<GlossaryRow[]>([]);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [eraseMode, setEraseMode] = useState<"fast" | "clean">("fast");
  const [translateModel, setTranslateModel] = useState("");
  const [dubProvider, setDubProvider] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleSelectSolution = (next: SolutionMode) => {
    setSolution(next);
    setEraseHardsubs(next !== "dub");
    if (next === "dub") {
      setBurnSubtitles(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handlePickNativeFile = async () => {
    try {
      const res = await api.pickLocalFile();
      if (!res.cancelled && res.path) {
        setLocalPath(res.path);
        if (!title && res.filename) {
          setTitle(res.filename.replace(/\.[^.]+$/, ""));
        }
      }
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "无法打开系统文件选择器", "error");
    }
  };

  const handleUploadFile = async (file: File) => {
    setUploading(true);
    try {
      const res = await api.uploadLocalVideo(file);
      setLocalPath(res.path);
      if (!title) {
        setTitle(file.name.replace(/\.[^.]+$/, ""));
      }
      pushToast(`已导入 ${file.name}`, "success");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "上传失败", "error");
    } finally {
      setUploading(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
  };

  const handleSniff = async (partOverride?: number) => {
    const trimmed = remoteUrl.trim();
    if (!trimmed) {
      setSniffError("请输入 YouTube / B 站链接、BV 号或公开视频 URL");
      return;
    }
    setSniffing(true);
    setSniffError(null);
    try {
      const res = await api.sniffRemote({
        url: trimmed,
        part: partOverride ?? (sniffResult ? fetchPart : undefined),
        cookies_from_browser:
          cookieMode === "none" ? "none" : cookieMode === "custom" ? "none" : "auto",
        cookie_string: cookieMode === "custom" ? customCookie.trim() || null : null,
      });
      setSniffResult(res);
      setFetchPart(res.part_number || 1);
      if (!title && res.title) {
        setTitle(res.title);
      }
      if (res.video_streams.length > 0) {
        const topQn = Math.max(...res.video_streams.map((s) => s.quality_id));
        setFetchQuality(String(topQn));
      } else {
        setFetchQuality("best");
      }
    } catch (err) {
      setSniffError(err instanceof Error ? err.message : "视频嗅探失败");
      setSniffResult(null);
    } finally {
      setSniffing(false);
    }
  };

  const defaultDubProvider = systemInfo?.defaults.dub ?? "qwen3_mlx";
  const baseDubOptions =
    systemInfo?.dub_providers && systemInfo.dub_providers.length > 0
      ? systemInfo.dub_providers
      : FALLBACK_DUB_OPTIONS;
  const dubOptions = baseDubOptions.some((opt) => opt.id === defaultDubProvider)
    ? baseDubOptions
    : [
        {
          id: defaultDubProvider,
          label: `默认 (${defaultDubProvider})`,
          description: "",
          recommended: true,
          requires_clean_vocals: false,
        },
        ...baseDubOptions,
      ];
  const selectedDubProvider = dubProvider || defaultDubProvider;
  const activeDubOption = dubOptions.find((opt) => opt.id === selectedDubProvider);

  const handleSubmit = async (autoStart: boolean) => {
    const uri = sourceMode === "local" ? localPath.trim() : remoteUrl.trim();
    if (!uri) {
      pushToast(sourceMode === "local" ? "请先选择本地视频文件" : "请先输入远程视频链接", "error");
      return;
    }

    const glossary: Record<string, string> = {};
    for (const row of glossaryRows) {
      if (row.src.trim() && row.tgt.trim()) {
        glossary[row.src.trim()] = row.tgt.trim();
      }
    }

    const config: Partial<ProjectConfig> = {
      solution,
      source_lang: sourceLang,
      target_lang: targetLang,
      category,
      diarize,
      skip_separate: skipSeparate,
      pause_after_translate: pauseAfterTranslate,
      erase_hardsubs: eraseHardsubs,
      erase_watermark: eraseWatermark,
      watermark_provider: eraseWatermark && watermarkProvider ? watermarkProvider : null,
      watermark_box: eraseWatermark && watermarkBox.trim() ? watermarkBox.trim() : null,
      burn_subtitles: burnSubtitles,
      bilingual,
      box_backdrop: burnSubtitles ? boxBackdrop : false,
      erase_mode: eraseMode,
      glossary,
      translate_model: translateModel.trim() || null,
      dub_provider:
        solution !== "sub" && dubProvider && dubProvider !== defaultDubProvider
          ? dubProvider
          : null,
      fetch_quality: fetchQuality,
      fetch_codec: fetchCodec,
      fetch_part: sourceMode === "remote" ? fetchPart : null,
      fetch_cookies_from_browser:
        cookieMode === "none" ? "none" : cookieMode === "custom" ? "none" : "auto",
      fetch_cookie: cookieMode === "custom" ? customCookie.trim() || null : null,
    };

    setSubmitting(true);
    try {
      const created = await api.createProject({
        title: title.trim() || undefined,
        source_type: sourceMode,
        source_uri: uri,
        cover_url: sniffResult?.cover_url ?? null,
        config,
        auto_start: autoStart,
      });
      pushToast(autoStart ? "项目已创建并加入本地队列" : "项目已创建", "success");
      onCreated(created.project_id);
      onClose();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "创建项目失败", "error");
    } finally {
      setSubmitting(false);
    }
  };

  // Deduplicate available quality options by numeric quality_id (highest first)
  const qualityOptions: Array<{ value: string; label: string }> = [];
  if (sniffResult) {
    const seenIds = new Set<number>();
    const sorted = [...sniffResult.video_streams].sort((a, b) => b.quality_id - a.quality_id);
    for (const s of sorted) {
      if (!seenIds.has(s.quality_id)) {
        seenIds.add(s.quality_id);
        qualityOptions.push({ value: String(s.quality_id), label: s.quality_label });
      }
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{
        background: "rgba(0, 0, 0, 0.34)",
        backdropFilter: "blur(8px)",
        WebkitBackdropFilter: "blur(8px)",
      }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="flex max-h-[90vh] w-full max-w-[680px] flex-col overflow-hidden rounded-[22px]"
        style={{
          background: "var(--bg-surface)",
          boxShadow: "var(--shadow-sheet)",
          border: "1px solid var(--border-subtle)",
        }}
      >
        {/* Sheet Header */}
        <div
          className="flex items-center justify-between px-6 py-4"
          style={{ borderBottom: "1px solid var(--border-subtle)" }}
        >
          <div>
            <h2 className="text-[17px] font-semibold tracking-tight">新建本地化项目</h2>
            <p className="mt-0.5 text-[12.5px]" style={{ color: "var(--text-secondary)" }}>
              导入本机视频或嗅探 B 站/公开链接，全链路在本地 Apple Silicon 运行
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full transition"
            style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
            aria-label="关闭"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5">
          {/* Source Type Segmented Control */}
          <SegmentedControl
            fullWidth
            value={sourceMode}
            onChange={(val) => {
              setSourceMode(val);
              setSniffError(null);
            }}
            options={[
              {
                value: "local",
                label: "本地视频文件",
                icon: <Film className="h-3.5 w-3.5" strokeWidth={1.8} />,
              },
              {
                value: "remote",
                label: "远程链接嗅探（YouTube / B 站 / URL）",
                icon: <Globe className="h-3.5 w-3.5" strokeWidth={1.8} />,
              },
            ]}
          />

          {/* Local Source Panel */}
          {sourceMode === "local" ? (
            <div className="space-y-3">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                className="flex flex-col items-center justify-center rounded-2xl px-6 py-7 text-center transition"
                style={{
                  background: dragOver ? "var(--accent-soft)" : "var(--bg-canvas)",
                  border: `1.5px dashed ${dragOver ? "var(--accent)" : "var(--border-strong)"}`,
                }}
              >
                <div
                  className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl"
                  style={{ background: "var(--bg-surface)", border: "1px solid var(--border-subtle)" }}
                >
                  {uploading ? (
                    <Loader2 className="h-5 w-5 animate-spin" style={{ color: "var(--accent)" }} />
                  ) : (
                    <Upload className="h-5 w-5" style={{ color: "var(--text-secondary)" }} />
                  )}
                </div>
                <p className="text-[13.5px] font-medium">
                  {localPath ? "已选定源视频" : "拖拽视频到此处，或直接从 Finder 零拷贝选取"}
                </p>
                {localPath ? (
                  <p
                    className="mt-1 max-w-full truncate rounded-lg px-2.5 py-1 font-mono text-[11.5px]"
                    style={{ background: "var(--bg-surface)", color: "var(--text-secondary)" }}
                  >
                    {localPath}
                  </p>
                ) : (
                  <p className="mt-1 text-[12px]" style={{ color: "var(--text-tertiary)" }}>
                    支持 MP4 / MOV / MKV · 零拷贝选择不会重复占用磁盘空间
                  </p>
                )}

                <div className="mt-4 flex flex-wrap items-center justify-center gap-2.5">
                  <button
                    type="button"
                    onClick={handlePickNativeFile}
                    className="flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-1.5 text-[13px] font-medium text-white transition"
                    style={{ background: "var(--accent)" }}
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                    <span>从 Finder 选择（零拷贝）</span>
                  </button>
                  <label
                    className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-medium transition"
                    style={{
                      background: "var(--bg-surface)",
                      border: "1px solid var(--border-subtle)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>浏览器上传</span>
                    <input
                      type="file"
                      accept="video/*"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void handleUploadFile(f);
                      }}
                    />
                  </label>
                </div>
              </div>

              <input
                type="text"
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
                placeholder="或直接粘贴本机绝对路径，例如 /Volumes/EXT/video.mp4"
                className="apple-input w-full rounded-xl px-3.5 py-2 text-[13px]"
              />
            </div>
          ) : (
            /* Remote Sniff (`ovd fetch`) Panel */
            <div className="space-y-3">
              <div className="flex gap-2">
                <div className="relative flex-1">
                  <Link2
                    className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2"
                    style={{ color: "var(--text-tertiary)" }}
                  />
                  <input
                    type="text"
                    value={remoteUrl}
                    onChange={(e) => setRemoteUrl(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && void handleSniff()}
                    placeholder="粘贴 YouTube、B 站链接、BV 号或公开视频 URL…"
                    className="apple-input w-full rounded-xl py-2.5 pr-3.5 pl-10 text-[13.5px]"
                  />
                </div>
                <button
                  type="button"
                  disabled={sniffing}
                  onClick={() => void handleSniff()}
                  className="flex shrink-0 cursor-pointer items-center gap-1.5 rounded-xl px-4 py-2 text-[13px] font-medium text-white transition disabled:opacity-60"
                  style={{ background: "var(--accent)" }}
                >
                  {sniffing ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Search className="h-4 w-4" />
                  )}
                  <span>{sniffing ? "嗅探中…" : "嗅探视频"}</span>
                </button>
              </div>

              {/* Cookie Mode Selector */}
              <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
                <span style={{ color: "var(--text-secondary)" }}>登录态读取方式：</span>
                <SegmentedControl
                  size="sm"
                  value={cookieMode}
                  onChange={setCookieMode}
                  options={[
                    { value: "auto", label: "自动读 Chrome" },
                    { value: "none", label: "游客模式" },
                    { value: "custom", label: "手动 Cookie" },
                  ]}
                />
              </div>

              {cookieMode === "custom" && (
                <input
                  type="password"
                  value={customCookie}
                  onChange={(e) => setCustomCookie(e.target.value)}
                  placeholder="输入 Cookie 字符串（如 SESSDATA=...; buvid3=...，仅本次使用不落盘）"
                  className="apple-input w-full rounded-xl px-3.5 py-2 text-[12.5px]"
                />
              )}

              {sniffError && (
                <div
                  className="flex items-start gap-2 rounded-xl px-3.5 py-2.5 text-[12.5px]"
                  style={{ background: "var(--danger-soft)", color: "var(--danger)" }}
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{sniffError}</span>
                </div>
              )}

              {/* Sniff Preview Card */}
              {sniffResult && (
                <div
                  className="rounded-2xl p-3.5"
                  style={{
                    background: "var(--bg-canvas)",
                    border: "1px solid var(--border-subtle)",
                  }}
                >
                  <div className="flex gap-3.5">
                    {sniffResult.proxied_cover_url && (
                      <img
                        src={sniffResult.proxied_cover_url}
                        alt={sniffResult.title}
                        className="h-20 w-36 shrink-0 rounded-xl object-cover"
                        style={{ background: "#141416" }}
                      />
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="line-clamp-2 text-[13.5px] font-semibold leading-snug">
                        {sniffResult.title}
                      </div>
                      <div
                        className="mt-1.5 flex flex-wrap items-center gap-2 text-[12px]"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {sniffResult.uploader && <span>{sniffResult.uploader}</span>}
                        <span className="tabular-nums">
                          · {formatDurationCompact(sniffResult.duration_sec)}
                        </span>
                        <span
                          className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium"
                          style={{
                            background:
                              sniffResult.auth_state === "guest"
                                ? "var(--warning-soft)"
                                : "var(--success-soft)",
                            color:
                              sniffResult.auth_state === "guest"
                                ? "var(--warning)"
                                : "var(--success)",
                          }}
                        >
                          <ShieldCheck className="h-3 w-3" />
                          {sniffResult.platform === "bilibili"
                            ? sniffResult.auth_state === "vip"
                              ? "大会员已解锁"
                              : sniffResult.auth_state === "logged_in"
                                ? "已登录 (1080P)"
                                : "游客 (最高 480P)"
                            : sniffResult.auth_state === "guest"
                              ? "公开访问"
                              : "已登录"}
                        </span>
                      </div>
                      {sniffResult.auth_warning && (
                        <p
                          className="mt-1.5 text-[11.5px]"
                          style={{ color: "var(--warning)" }}
                        >
                          {sniffResult.auth_warning}
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Part + Quality + Codec Selectors */}
                  <div className="mt-3.5 grid grid-cols-3 gap-2.5">
                    {sniffResult.parts.length > 1 && (
                      <div>
                        <label
                          className="mb-1 block text-[11.5px] font-medium"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          分 P 选择 ({sniffResult.parts.length})
                        </label>
                        <select
                          value={fetchPart}
                          onChange={(e) => {
                            const p = Number(e.target.value);
                            setFetchPart(p);
                            void handleSniff(p);
                          }}
                          className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px]"
                        >
                          {sniffResult.parts.map((pt) => (
                            <option key={pt.part_id} value={pt.part_number}>
                              P{pt.part_number} · {pt.title}
                            </option>
                          ))}
                        </select>
                      </div>
                    )}
                    <div>
                      <label
                        className="mb-1 block text-[11.5px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        目标清晰度
                      </label>
                      <select
                        value={fetchQuality}
                        onChange={(e) => setFetchQuality(e.target.value)}
                        className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px]"
                      >
                        <option value="best">最高可用画质</option>
                        {qualityOptions.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label
                        className="mb-1 block text-[11.5px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        视频编码
                      </label>
                      <select
                        value={fetchCodec}
                        onChange={(e) =>
                          setFetchCodec(e.target.value as "auto" | "avc" | "hevc" | "av1")
                        }
                        className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px]"
                      >
                        <option value="auto">自动优选</option>
                        <option value="avc">H.264 (AVC 兼容性最好)</option>
                        <option value="hevc">H.265 (HEVC)</option>
                        <option value="av1">AV1</option>
                      </select>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Project Title & Language Direction */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
            <div className="sm:col-span-7">
              <label
                className="mb-1.5 block text-[12.5px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                项目名称
              </label>
              <input
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="留空将自动使用视频标题或文件名"
                className="apple-input w-full rounded-xl px-3.5 py-2 text-[13.5px]"
              />
            </div>

            <div className="sm:col-span-5">
              <label
                className="mb-1.5 block text-[12.5px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                语言方向
              </label>
              <div className="flex items-center gap-1.5">
                <select
                  aria-label="源语言"
                  value={sourceLang}
                  onChange={(e) => {
                    const next = e.target.value;
                    setSourceLang(next);
                    if (next === targetLang) {
                      setTargetLang(next === "zh" ? "en" : "zh");
                    }
                  }}
                  className="apple-input min-w-0 flex-1 rounded-xl px-2.5 py-2 text-[13px]"
                >
                  {LANGUAGE_OPTIONS.map((lang) => (
                    <option key={lang.value} value={lang.value}>
                      {lang.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => {
                    setSourceLang(targetLang);
                    setTargetLang(sourceLang);
                  }}
                  title="互换源语言与目标语言"
                  aria-label="互换源语言与目标语言"
                  className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full transition hover:opacity-80"
                  style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
                >
                  <ArrowLeftRight className="h-3.5 w-3.5" />
                </button>
                <select
                  aria-label="目标语言"
                  value={targetLang}
                  onChange={(e) => {
                    const next = e.target.value;
                    setTargetLang(next);
                    if (next === sourceLang) {
                      setSourceLang(next === "zh" ? "en" : "zh");
                    }
                  }}
                  className="apple-input min-w-0 flex-1 rounded-xl px-2.5 py-2 text-[13px]"
                >
                  {LANGUAGE_OPTIONS.map((lang) => (
                    <option key={lang.value} value={lang.value}>
                      {lang.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Solution Selector Cards (Quick Presets) */}
          <div>
            <label
              className="mb-2 block text-[12.5px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              处理方案预设
            </label>
            <div className="grid grid-cols-3 gap-2.5">
              {(
                [
                  {
                    id: "full",
                    name: "全本地化",
                    desc: "克隆配音 + 擦除原硬字幕 + 新字幕",
                  },
                  {
                    id: "dub",
                    name: "仅克隆配音",
                    desc: "替换语音、保留原画面 + 导出字幕",
                  },
                  {
                    id: "sub",
                    name: "仅字幕翻译",
                    desc: "保留原声，擦除原硬字幕 + 新字幕",
                  },
                ] as const
              ).map((item) => {
                const active = solution === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectSolution(item.id)}
                    className="cursor-pointer rounded-2xl p-3 text-left transition"
                    style={{
                      background: active ? "var(--accent-soft)" : "var(--bg-canvas)",
                      border: `1.5px solid ${active ? "var(--accent)" : "var(--border-subtle)"}`,
                    }}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[13px] font-semibold">{item.name}</span>
                      {active && (
                        <span
                          className="flex h-4 w-4 items-center justify-center rounded-full text-white"
                          style={{ background: "var(--accent)" }}
                        >
                          <Check className="h-2.5 w-2.5" strokeWidth={3} />
                        </span>
                      )}
                    </div>
                    <p
                      className="mt-1 text-[11.5px] leading-relaxed"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {item.desc}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Subtitle & Video Output */}
          <div
            className="space-y-3 rounded-2xl p-4"
            style={{ background: "var(--bg-canvas)", border: "1px solid var(--border-subtle)" }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-[13px] font-semibold">字幕与画面输出</div>
                <p className="mt-0.5 text-[11.5px]" style={{ color: "var(--text-secondary)" }}>
                  {burnSubtitles
                    ? "将排版后的 ASS 字幕烧录进画面，并同步导出 .srt / .ass 字幕文件"
                    : "不压入画面、视频流无损直通，仅独立输出 .srt / .ass 字幕文件"}
                </p>
              </div>
              <SegmentedControl
                size="sm"
                value={burnSubtitles ? "burn" : "external"}
                onChange={(val) => setBurnSubtitles(val === "burn")}
                options={[
                  { value: "external", label: "仅外挂字幕" },
                  { value: "burn", label: "烧录硬字幕" },
                ]}
              />
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {(
                [
                  {
                    key: "erase",
                    checked: eraseHardsubs,
                    disabled: false,
                    set: setEraseHardsubs,
                    label: "擦除原硬字幕",
                    hint: "无硬字幕原片可关闭提速",
                  },
                  {
                    key: "watermark",
                    checked: eraseWatermark,
                    disabled: false,
                    set: setEraseWatermark,
                    label: "去除 B 站水印",
                    hint: "仅精准擦除 B 站官方角标（默认关闭）",
                  },
                  {
                    key: "bilingual",
                    checked: bilingual,
                    disabled: false,
                    set: setBilingual,
                    label: "双语字幕",
                    hint: "主行译文 + 次行原文对照",
                  },
                  {
                    key: "backdrop",
                    checked: burnSubtitles && boxBackdrop,
                    disabled: !burnSubtitles,
                    set: setBoxBackdrop,
                    label: "半透明底框",
                    hint: burnSubtitles ? "复杂画面提升可读性" : "仅烧录硬字幕时生效",
                  },
                ] as const
              ).map((sw) => (
                <label
                  key={sw.key}
                  className={`flex flex-col gap-0.5 rounded-xl px-3 py-2 transition select-none ${
                    sw.disabled ? "cursor-not-allowed opacity-55" : "cursor-pointer"
                  }`}
                  style={{
                    background: sw.checked ? "var(--accent-soft)" : "var(--bg-surface)",
                    border: `1px solid ${sw.checked ? "var(--accent)" : "var(--border-subtle)"}`,
                  }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-[12px] font-medium">{sw.label}</span>
                    <input
                      type="checkbox"
                      checked={sw.checked}
                      disabled={sw.disabled}
                      onChange={(e) => sw.set(e.target.checked)}
                      className="accent-[var(--accent)]"
                    />
                  </div>
                  <span className="truncate text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                    {sw.hint}
                  </span>
                </label>
              ))}
            </div>
          </div>

          {/* Genre & Workflow Switches */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label
                className="mb-2 block text-[12.5px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                视频场景预设
              </label>
              <SegmentedControl
                fullWidth
                size="sm"
                value={category}
                onChange={setCategory}
                options={[
                  { value: "knowledge", label: "知识科普" },
                  { value: "drama", label: "竖屏短剧" },
                  { value: "mixed", label: "综合" },
                ]}
              />
            </div>

            <div className="space-y-2">
              <label
                className="block text-[12.5px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                处理流程
              </label>
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    {
                      checked: pauseAfterTranslate,
                      set: setPauseAfterTranslate,
                      label: "翻译后暂停审校",
                    },
                    {
                      checked: skipSeparate,
                      set: setSkipSeparate,
                      label: "纯口播跳过分离",
                    },
                  ] as const
                ).map((sw) => (
                  <label
                    key={sw.label}
                    className="flex cursor-pointer items-center gap-2 rounded-xl px-2.5 py-1.5 text-[12px] transition select-none"
                    style={{
                      background: sw.checked ? "var(--accent-soft)" : "var(--bg-canvas)",
                      border: `1px solid ${sw.checked ? "var(--accent)" : "var(--border-subtle)"}`,
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={sw.checked}
                      onChange={(e) => sw.set(e.target.checked)}
                      className="accent-[var(--accent)]"
                    />
                    <span className="truncate">{sw.label}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>

          {/* Glossary Quick Editor */}
          <div>
            <div className="mb-2 flex items-center justify-between">
              <label
                className="text-[12.5px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                初始术语表（可选，锁定品牌名与角色译法）
              </label>
              <button
                type="button"
                onClick={() => setGlossaryRows((r) => [...r, { src: "", tgt: "" }])}
                className="flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-0.5 text-[12px] font-medium transition"
                style={{ color: "var(--accent)", background: "var(--accent-soft)" }}
              >
                <Plus className="h-3 w-3" />
                添加词条
              </button>
            </div>
            {glossaryRows.length > 0 && (
              <div className="space-y-2">
                {glossaryRows.map((row, idx) => (
                  <div key={idx} className="flex items-center gap-2">
                    <input
                      type="text"
                      value={row.src}
                      onChange={(e) =>
                        setGlossaryRows((rows) =>
                          rows.map((r, i) => (i === idx ? { ...r, src: e.target.value } : r)),
                        )
                      }
                      placeholder={
                        sourceLang === "en" && targetLang === "zh"
                          ? "原词（如 OpenAI / Transformer）"
                          : "原词（如 享界V8）"
                      }
                      className="apple-input flex-1 rounded-xl px-3 py-1.5 text-[12.5px]"
                    />
                    <span style={{ color: "var(--text-tertiary)" }}>→</span>
                    <input
                      type="text"
                      value={row.tgt}
                      onChange={(e) =>
                        setGlossaryRows((rows) =>
                          rows.map((r, i) => (i === idx ? { ...r, tgt: e.target.value } : r)),
                        )
                      }
                      placeholder={
                        sourceLang === "en" && targetLang === "zh"
                          ? "固定译名（如 OpenAI / 变换器）"
                          : "固定译名（如 Stelato V8）"
                      }
                      className="apple-input flex-1 rounded-xl px-3 py-1.5 text-[12.5px]"
                    />
                    <button
                      type="button"
                      onClick={() => setGlossaryRows((rows) => rows.filter((_, i) => i !== idx))}
                      className="cursor-pointer rounded-lg p-1.5 opacity-60 hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Collapsible Advanced Provider Overrides */}
          <div
            className="rounded-2xl"
            style={{ background: "var(--bg-canvas)", border: "1px solid var(--border-subtle)" }}
          >
            <button
              type="button"
              onClick={() => setAdvancedOpen((v) => !v)}
              className="flex w-full cursor-pointer items-center justify-between px-4 py-2.5 text-[12.5px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              <span>高级选项（默认采用本地最优配置）</span>
              {advancedOpen ? (
                <ChevronUp className="h-4 w-4" />
              ) : (
                <ChevronDown className="h-4 w-4" />
              )}
            </button>
            {advancedOpen && (
              <div
                className="space-y-3 px-4 pt-2.5 pb-4"
                style={{ borderTop: "1px solid var(--border-subtle)" }}
              >
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <div className={solution === "sub" ? "opacity-55" : ""}>
                    <label
                      className="mb-1 block text-[11.5px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      配音引擎{solution === "sub" ? "（仅字幕模式不适用）" : ""}
                    </label>
                    <select
                      value={selectedDubProvider}
                      disabled={solution === "sub"}
                      onChange={(e) => setDubProvider(e.target.value)}
                      className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px] disabled:cursor-not-allowed"
                    >
                      {dubOptions.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className={!eraseHardsubs && !eraseWatermark ? "opacity-55" : ""}>
                    <label
                      className="mb-1 block text-[11.5px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      擦除画质档{!eraseHardsubs && !eraseWatermark ? "（未开启擦除）" : ""}
                    </label>
                    <select
                      value={eraseMode}
                      disabled={!eraseHardsubs && !eraseWatermark}
                      onChange={(e) => setEraseMode(e.target.value as "fast" | "clean")}
                      className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px] disabled:cursor-not-allowed"
                    >
                      <option value="fast">均衡快速 (LaMa MPS)</option>
                      <option value="clean">影视洁净 (ProPainter MPS)</option>
                    </select>
                  </div>
                  <div>
                    <label
                      className="mb-1 block text-[11.5px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      翻译模型覆盖
                    </label>
                    <input
                      type="text"
                      value={translateModel}
                      onChange={(e) => setTranslateModel(e.target.value)}
                      placeholder={systemInfo?.defaults.translate_model ?? "deepseek-chat"}
                      className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px]"
                    />
                  </div>
                </div>

                {/* Configurable Bilibili Watermark Engine & Optional Manual Box Fallback */}
                <div className={`grid grid-cols-1 gap-3 sm:grid-cols-2 ${!eraseWatermark ? "opacity-55" : ""}`}>
                  <div>
                    <label
                      className="mb-1 block text-[11.5px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      水印擦除引擎{!eraseWatermark ? "（需先勾选去除 B 站水印）" : ""}
                    </label>
                    <select
                      value={watermarkProvider}
                      disabled={!eraseWatermark}
                      onChange={(e) => setWatermarkProvider(e.target.value)}
                      className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px] disabled:cursor-not-allowed"
                    >
                      <option value="">跟随擦除画质档（推荐）</option>
                      <option value="lama_mps">均衡快速 (LaMa MPS · 静帧缓存)</option>
                      <option value="propainter_mps">影视洁净 (ProPainter MPS)</option>
                      <option value="fast_opencv">极速轻量 (OpenCV CPU)</option>
                    </select>
                  </div>
                  <div>
                    <label
                      className="mb-1 block text-[11.5px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      自定义水印坐标（可选兜底）
                    </label>
                    <input
                      type="text"
                      value={watermarkBox}
                      disabled={!eraseWatermark}
                      onChange={(e) => setWatermarkBox(e.target.value)}
                      placeholder="留空自动精准检测 B 站水印，或填 x1,y1,x2,y2"
                      className="apple-input w-full rounded-xl px-2.5 py-1.5 text-[12.5px] disabled:cursor-not-allowed"
                    />
                  </div>
                </div>

                <label
                  className="flex cursor-pointer items-center justify-between gap-3 rounded-xl px-3 py-2 transition select-none"
                  style={{
                    background: "var(--bg-surface)",
                    border: "1px solid var(--border-subtle)",
                  }}
                >
                  <div>
                    <div className="text-[12px] font-medium">多说话人识别（声纹聚类）</div>
                    <div className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                      单人口播可关闭以提速，避免单人被误拆成多个说话人导致音色漂移
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={diarize}
                    onChange={(e) => setDiarize(e.target.checked)}
                    className="accent-[var(--accent)]"
                  />
                </label>

                {solution !== "sub" && activeDubOption?.description && (
                  <p
                    className="text-[11.5px] leading-relaxed"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    配音说明：{activeDubOption.description}
                  </p>
                )}
                {solution !== "sub" && activeDubOption?.requires_clean_vocals && skipSeparate && (
                  <div
                    className="flex items-start gap-1.5 rounded-xl px-3 py-2 text-[11.5px] leading-relaxed"
                    style={{ background: "var(--warning-soft)", color: "var(--warning)" }}
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>
                      已勾选「纯口播跳过分离」：若原声含底噪或配乐，ICL 模式容易在译文开头串入杂音，建议关闭跳过分离或改用「标准均衡」。
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Footer Actions */}
        <div
          className="flex items-center justify-between px-6 py-3.5"
          style={{
            borderTop: "1px solid var(--border-subtle)",
            background: "var(--bg-canvas)",
          }}
        >
          <span className="text-[12px]" style={{ color: "var(--text-tertiary)" }}>
            {pauseAfterTranslate ? "将在 04 翻译完成后暂停，便于人工审校译文" : "将连续执行至最终成片渲染"}
          </span>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              disabled={submitting}
              onClick={() => void handleSubmit(false)}
              className="cursor-pointer rounded-full px-4 py-1.5 text-[13px] font-medium transition disabled:opacity-50"
              style={{
                background: "var(--bg-surface)",
                border: "1px solid var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              仅创建
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => void handleSubmit(true)}
              className="flex cursor-pointer items-center gap-1.5 rounded-full px-5 py-1.5 text-[13px] font-medium text-white transition active:scale-[0.98] disabled:opacity-50"
              style={{
                background: "var(--accent)",
                boxShadow: "0 2px 8px rgba(0, 113, 227, 0.3)",
              }}
            >
              {submitting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              <span>创建并开始处理</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
