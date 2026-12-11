import {
  AlertTriangle,
  Check,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Volume2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReviewSegment, SegmentPatchItem, SpeakerView } from "../api/types";
import { formatTimecode } from "../utils/format";
import { SegmentedControl } from "./SegmentedControl";

interface ReviewSegmentsPanelProps {
  segments: ReviewSegment[];
  speakers: SpeakerView[];
  dirtyDubIds: string[];
  hasDub: boolean;
  hasTranslation: boolean;
  isBusy: boolean;
  currentTime: number;
  onSeekTo: (sec: number) => void;
  onSavePatches: (patches: SegmentPatchItem[]) => Promise<void>;
  onRedubSegments: (segmentIds: string[], autoRemixRender: boolean) => Promise<void>;
  onRemixAndRender: () => Promise<void>;
}

interface DraftEdit {
  source_text?: string;
  translated_text?: string;
  speaker_id?: string;
}

function AutoGrowTextarea({
  value,
  onChange,
  className,
}: {
  value: string;
  onChange: (val: string) => void;
  className?: string;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [value]);

  return (
    <textarea
      ref={ref}
      rows={1}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className={`${className ?? ""} resize-none overflow-hidden`}
    />
  );
}

export function ReviewSegmentsPanel({
  segments,
  speakers,
  dirtyDubIds,
  hasDub,
  hasTranslation,
  isBusy,
  currentTime,
  onSeekTo,
  onSavePatches,
  onRedubSegments,
  onRemixAndRender,
}: ReviewSegmentsPanelProps) {
  const [drafts, setDrafts] = useState<Record<string, DraftEdit>>({});
  const [saving, setSaving] = useState(false);
  const [query, setQuery] = useState("");
  const [filterMode, setFilterMode] = useState<"all" | "fast" | "dirty">("all");
  const [speakerFilter, setSpeakerFilter] = useState<string>("all");
  const [playingSegId, setPlayingSegId] = useState<string | null>(null);
  const clipAudioRef = useRef<HTMLAudioElement | null>(null);

  const dirtySet = useMemo(() => new Set(dirtyDubIds), [dirtyDubIds]);
  const speakerNameMap = useMemo(
    () => Object.fromEntries(speakers.map((s) => [s.speaker_id, s.display_name])),
    [speakers],
  );

  // Drop stale drafts whose values already match server data
  useEffect(() => {
    setDrafts((prev) => {
      const segMap = new Map(segments.map((s) => [s.segment_id, s]));
      const next: Record<string, DraftEdit> = {};
      for (const [sid, d] of Object.entries(prev)) {
        const base = segMap.get(sid);
        if (!base) continue;
        const cleaned: DraftEdit = {};
        if (d.source_text !== undefined && d.source_text !== base.source_text) {
          cleaned.source_text = d.source_text;
        }
        if (d.translated_text !== undefined && d.translated_text !== base.translated_text) {
          cleaned.translated_text = d.translated_text;
        }
        if (d.speaker_id !== undefined && d.speaker_id !== base.speaker_id) {
          cleaned.speaker_id = d.speaker_id;
        }
        if (Object.keys(cleaned).length > 0) {
          next[sid] = cleaned;
        }
      }
      return Object.keys(next).length === Object.keys(prev).length ? prev : next;
    });
  }, [segments]);

  const unsavedPatches = useMemo<SegmentPatchItem[]>(() => {
    return Object.entries(drafts).map(([segment_id, d]) => ({
      segment_id,
      ...d,
    }));
  }, [drafts]);

  const handleSave = async () => {
    if (unsavedPatches.length === 0) return;
    setSaving(true);
    try {
      await onSavePatches(unsavedPatches);
      setDrafts({});
    } finally {
      setSaving(false);
    }
  };

  // Cmd/Ctrl + S shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
        if (unsavedPatches.length > 0) {
          e.preventDefault();
          void handleSave();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  // Stop preview clip on unmount
  useEffect(() => {
    return () => {
      clipAudioRef.current?.pause();
    };
  }, []);

  const togglePlayClip = (seg: ReviewSegment) => {
    if (!seg.dub_audio_url) return;
    if (playingSegId === seg.segment_id) {
      clipAudioRef.current?.pause();
      setPlayingSegId(null);
      return;
    }
    if (!clipAudioRef.current) {
      clipAudioRef.current = new Audio();
      clipAudioRef.current.onended = () => setPlayingSegId(null);
      clipAudioRef.current.onerror = () => setPlayingSegId(null);
    }
    clipAudioRef.current.src = seg.dub_audio_url;
    setPlayingSegId(seg.segment_id);
    void clipAudioRef.current.play().catch(() => setPlayingSegId(null));
  };

  const handleSingleRedub = async (segId: string) => {
    const d = drafts[segId];
    if (d) {
      await onSavePatches([{ segment_id: segId, ...d }]);
      setDrafts((prev) => {
        const next = { ...prev };
        delete next[segId];
        return next;
      });
    }
    await onRedubSegments([segId], false);
  };

  const handleBatchRedub = async () => {
    const idsToDub = new Set(dirtyDubIds);
    if (unsavedPatches.length > 0) {
      for (const p of unsavedPatches) {
        if (p.translated_text !== undefined || p.speaker_id !== undefined) {
          idsToDub.add(p.segment_id);
        }
      }
      await handleSave();
    }
    const target = Array.from(idsToDub);
    if (target.length === 0) return;
    await onRedubSegments(target, true);
  };

  const fastCount = useMemo(
    () =>
      segments.filter(
        (s) => (s.applied_speed_ratio ?? s.estimated_speed_ratio ?? 1.0) > 1.25,
      ).length,
    [segments],
  );

  const pendingRedubCount = useMemo(() => {
    const merged = new Set(dirtyDubIds);
    for (const p of unsavedPatches) {
      if (p.translated_text !== undefined || p.speaker_id !== undefined) {
        merged.add(p.segment_id);
      }
    }
    return merged.size;
  }, [dirtyDubIds, unsavedPatches]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return segments.filter((s) => {
      const d = drafts[s.segment_id];
      const srcTxt = d?.source_text ?? s.source_text;
      const tgtTxt = d?.translated_text ?? s.translated_text;
      const spk = d?.speaker_id ?? s.speaker_id;

      if (speakerFilter !== "all" && spk !== speakerFilter) return false;
      if (filterMode === "fast") {
        const ratio = s.applied_speed_ratio ?? s.estimated_speed_ratio ?? 1.0;
        if (ratio <= 1.25) return false;
      }
      if (filterMode === "dirty") {
        if (!dirtySet.has(s.segment_id) && !d) return false;
      }
      if (q) {
        return (
          srcTxt.toLowerCase().includes(q) ||
          tgtTxt.toLowerCase().includes(q) ||
          s.segment_id.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [segments, drafts, speakerFilter, filterMode, query, dirtySet]);

  if (segments.length === 0) {
    return (
      <div className="apple-card flex flex-col items-center justify-center rounded-2xl px-6 py-16 text-center">
        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl bg-[#EAF4FF] dark:bg-[#007AFF]/15 text-[#007AFF] dark:text-[#409CFF]">
          <Sparkles className="h-5 w-5" strokeWidth={1.8} />
        </div>
        <p className="text-sm font-bold text-[#1D1D1F] dark:text-white">
          尚未生成转写与翻译文本
        </p>
        <p className="mt-1 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
          点击顶部「开始运行流水线」执行至转写/翻译阶段后，即可在此逐句审校、调优译文与局部重配音。
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3.5">
      {/* Filter & Actions Toolbar */}
      <div className="apple-card flex flex-col gap-3 rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="relative min-w-[180px] flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3 w-3.5 h-3.5 -translate-y-1/2 text-[#86868B]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={`搜索 ${segments.length} 条台词原文或译文…`}
              className="apple-input w-full rounded-xl py-1.5 pr-3 pl-8 text-xs outline-none focus:ring-2 focus:ring-[#007AFF]/30 placeholder-[#86868B]"
            />
          </div>

          <SegmentedControl
            size="sm"
            value={filterMode}
            onChange={setFilterMode}
            options={[
              { value: "all", label: "全部", badge: segments.length },
              { value: "fast", label: "语速偏快", badge: fastCount },
              { value: "dirty", label: "待重配", badge: pendingRedubCount },
            ]}
          />

          {speakers.length > 1 && (
            <select
              value={speakerFilter}
              onChange={(e) => setSpeakerFilter(e.target.value)}
              className="apple-input rounded-xl px-3 py-1.5 text-xs font-semibold outline-none cursor-pointer"
            >
              <option value="all">全部说话人</option>
              {speakers.map((sp) => (
                <option key={sp.speaker_id} value={sp.speaker_id}>
                  {sp.display_name} ({sp.segment_count})
                </option>
              ))}
            </select>
          )}
        </div>

        {(unsavedPatches.length > 0 || pendingRedubCount > 0 || hasDub) && (
          <div className="flex flex-wrap items-center justify-between gap-2 pt-2.5 border-t border-black/[0.05] dark:border-white/[0.06]">
            <div className="text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
              {unsavedPatches.length > 0 ? (
                <span className="font-semibold text-[#007AFF] dark:text-[#409CFF]">
                  {unsavedPatches.length} 处修改未保存（⌘S 快速保存）
                </span>
              ) : pendingRedubCount > 0 ? (
                <span className="font-semibold text-[#B25000] dark:text-[#FFB340]">
                  {pendingRedubCount} 句译文已修改，批量重配只需加载一次本地模型
                </span>
              ) : (
                <span>点击任意时间码跳转预览；修改译文后可按需单句或批量重配</span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {unsavedPatches.length > 0 && (
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => void handleSave()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#007AFF] hover:bg-[#0062CC] px-3.5 py-1.5 text-xs font-semibold text-white transition disabled:opacity-50 shadow-xs"
                >
                  {saving ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Save className="h-3.5 w-3.5" />
                  )}
                  <span>保存修改</span>
                </button>
              )}

              {hasDub && pendingRedubCount > 0 && (
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleBatchRedub()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340] border border-[#FF9500]/25 transition disabled:opacity-45 hover:opacity-90"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  <span>重配已改 {pendingRedubCount} 句并更新成片</span>
                </button>
              )}

              {hasDub && pendingRedubCount === 0 && (
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void onRemixAndRender()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-white hover:bg-black/[0.08] dark:hover:bg-white/[0.12] transition disabled:opacity-45"
                >
                  <Volume2 className="h-3.5 w-3.5" />
                  <span>重新混音与渲染</span>
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Segment Cards List */}
      <div className="space-y-2.5 pb-6">
        {filtered.map((seg) => {
          const d = drafts[seg.segment_id];
          const srcVal = d?.source_text ?? seg.source_text;
          const tgtVal = d?.translated_text ?? seg.translated_text;
          const spkVal = d?.speaker_id ?? seg.speaker_id;

          const startT = seg.aligned_start_sec ?? seg.start_sec;
          const endT = seg.aligned_end_sec ?? seg.end_sec;
          const isCurrent = currentTime >= startT && currentTime <= endT;
          const isUnsaved = Boolean(d);
          const isDirty = dirtySet.has(seg.segment_id);
          const speedRatio = seg.applied_speed_ratio ?? seg.estimated_speed_ratio;
          const isFast = speedRatio !== null && speedRatio > 1.25;
          const isClipPlaying = playingSegId === seg.segment_id;

          return (
            <div
              key={seg.segment_id}
              className={`apple-card relative overflow-hidden rounded-2xl p-4 transition ${
                isCurrent
                  ? "border-[#007AFF] ring-2 ring-[#007AFF]/20"
                  : isUnsaved
                    ? "border-[#007AFF]/50"
                    : ""
              }`}
            >
              {/* Active playback accent indicator bar */}
              {isCurrent && (
                <div className="absolute inset-y-3 left-0 w-[3px] rounded-r-full bg-[#007AFF]" />
              )}

              {/* Segment Header Row */}
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="tabular-nums text-xs font-bold text-[#86868B] dark:text-[#8E8E93]">
                    #{String(seg.index).padStart(2, "0")}
                  </span>

                  <button
                    type="button"
                    onClick={() => onSeekTo(startT)}
                    className={`tabular-nums cursor-pointer rounded-full px-2.5 py-0.5 text-[11px] font-semibold transition hover:opacity-85 ${
                      isCurrent
                        ? "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]"
                        : "bg-black/[0.05] dark:bg-white/[0.08] text-[#6E6E73] dark:text-[#AEAEB2]"
                    }`}
                    title="点击跳转到视频对应位置"
                  >
                    {formatTimecode(startT)} – {formatTimecode(endT)}
                  </button>

                  {speakers.length > 0 && (
                    <select
                      value={spkVal}
                      onChange={(e) =>
                        setDrafts((prev) => ({
                          ...prev,
                          [seg.segment_id]: {
                            ...prev[seg.segment_id],
                            speaker_id: e.target.value,
                          },
                        }))
                      }
                      className="apple-input cursor-pointer rounded-full px-2.5 py-0.5 text-[11px] font-semibold outline-none"
                    >
                      {speakers.map((sp) => (
                        <option key={sp.speaker_id} value={sp.speaker_id}>
                          {speakerNameMap[sp.speaker_id] || sp.speaker_id}
                        </option>
                      ))}
                    </select>
                  )}

                  {speedRatio !== null && (
                    <span
                      className={`tabular-nums inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                        isFast
                          ? "bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]"
                          : "bg-[#EAF7ED] text-[#248A3D] dark:bg-[#34C759]/20 dark:text-[#34C759]"
                      }`}
                      title={
                        isFast
                          ? "译文相对原声窗口略长，可适当精简译文用词降低语速"
                          : "语速自然适中"
                      }
                    >
                      {isFast && <AlertTriangle className="h-3 w-3" />}
                      {speedRatio.toFixed(2)}x
                    </span>
                  )}

                  {isUnsaved && (
                    <span className="rounded-full px-2 py-0.5 text-[10.5px] font-semibold bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]">
                      未保存
                    </span>
                  )}
                  {!isUnsaved && isDirty && (
                    <span className="rounded-full px-2 py-0.5 text-[10.5px] font-semibold bg-[#FFF4E5] text-[#B25000] dark:bg-[#FF9500]/20 dark:text-[#FFB340]">
                      待重配音
                    </span>
                  )}
                </div>

                {/* Single Segment Audio Preview + Redub */}
                <div className="flex items-center gap-1.5">
                  {seg.has_dub_audio && (
                    <button
                      type="button"
                      onClick={() => togglePlayClip(seg)}
                      className={`inline-flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                        isClipPlaying
                          ? "bg-[#007AFF] text-white shadow-xs"
                          : "bg-black/[0.05] dark:bg-white/[0.08] text-[#1D1D1F] dark:text-[#E5E5EA] hover:bg-black/[0.08] dark:hover:bg-white/[0.12]"
                      }`}
                    >
                      {isClipPlaying ? (
                        <Pause className="h-3 w-3 fill-current" />
                      ) : (
                        <Play className="h-3 w-3 fill-current" />
                      )}
                      <span className="tabular-nums">
                        试听 {seg.dub_duration_sec ? `${seg.dub_duration_sec.toFixed(1)}s` : ""}
                      </span>
                    </button>
                  )}

                  {hasDub && hasTranslation && (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleSingleRedub(seg.segment_id)}
                      title="仅重新合成此句克隆配音"
                      className={`inline-flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition disabled:opacity-40 ${
                        isDirty || isUnsaved
                          ? "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]"
                          : "apple-subcard text-[#6E6E73] dark:text-[#AEAEB2] hover:text-[#1D1D1F] dark:hover:text-white"
                      }`}
                    >
                      {isDirty || isUnsaved ? (
                        <RefreshCw className="h-3 w-3" />
                      ) : (
                        <Check className="h-3 w-3 opacity-70" />
                      )}
                      <span>重配此句</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Editable Source & Target Lines */}
              <div className="space-y-2">
                <div className="flex items-start gap-2.5">
                  <span className="mt-2 w-8 shrink-0 text-[11px] font-semibold text-[#86868B] dark:text-[#8E8E93]">
                    原文
                  </span>
                  <AutoGrowTextarea
                    value={srcVal}
                    onChange={(val) =>
                      setDrafts((prev) => ({
                        ...prev,
                        [seg.segment_id]: {
                          ...prev[seg.segment_id],
                          source_text: val,
                        },
                      }))
                    }
                    className="apple-input w-full rounded-xl px-3 py-1.5 text-[13px] leading-relaxed text-[#6E6E73] dark:text-[#AEAEB2] outline-none focus:ring-2 focus:ring-[#007AFF]/30"
                  />
                </div>

                {hasTranslation && (
                  <div className="flex items-start gap-2.5">
                    <span className="mt-2 w-8 shrink-0 text-[11px] font-semibold text-[#007AFF] dark:text-[#409CFF]">
                      译文
                    </span>
                    <AutoGrowTextarea
                      value={tgtVal}
                      onChange={(val) =>
                        setDrafts((prev) => ({
                          ...prev,
                          [seg.segment_id]: {
                            ...prev[seg.segment_id],
                            translated_text: val,
                          },
                        }))
                      }
                      className="apple-input w-full rounded-xl px-3 py-1.5 text-[13px] font-semibold leading-relaxed text-[#1D1D1F] dark:text-white outline-none focus:ring-2 focus:ring-[#007AFF]/30"
                    />
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {filtered.length === 0 && (
          <div className="apple-card rounded-2xl py-12 text-center text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
            没有符合当前筛选条件的台词
          </div>
        )}
      </div>
    </div>
  );
}
