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
  style,
}: {
  value: string;
  onChange: (val: string) => void;
  className?: string;
  style?: React.CSSProperties;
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
      style={style}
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
    // Auto-save unsaved edits for this segment before redubbing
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
        <Sparkles className="mb-3 h-7 w-7 opacity-40" strokeWidth={1.6} />
        <p className="text-[14px] font-medium">尚未生成转写与翻译文本</p>
        <p className="mt-1 text-[12.5px]" style={{ color: "var(--text-secondary)" }}>
          点击顶部「开始运行」执行至转写/翻译阶段后，即可在此逐句审校、调优译文与局部重配音。
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {/* Sticky Toolbar */}
      <div className="apple-card flex flex-col gap-2.5 rounded-2xl p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="relative min-w-[180px] flex-1">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2"
              style={{ color: "var(--text-tertiary)" }}
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={`搜索 ${segments.length} 条台词原文或译文…`}
              className="apple-input w-full rounded-full py-1.5 pr-3 pl-8 text-[12.5px]"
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
              className="apple-input rounded-full px-3 py-1 text-[12px]"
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

        {/* Save / Batch Redub / Remix Action Strip */}
        {(unsavedPatches.length > 0 || pendingRedubCount > 0 || hasDub) && (
          <div
            className="flex flex-wrap items-center justify-between gap-2 pt-2"
            style={{ borderTop: "1px solid var(--border-subtle)" }}
          >
            <div className="text-[12px]" style={{ color: "var(--text-secondary)" }}>
              {unsavedPatches.length > 0 ? (
                <span style={{ color: "var(--accent)", fontWeight: 500 }}>
                  {unsavedPatches.length} 处修改未保存（⌘S 快速保存）
                </span>
              ) : pendingRedubCount > 0 ? (
                <span style={{ color: "var(--warning)", fontWeight: 500 }}>
                  {pendingRedubCount} 句译文已修改，批量重配只需加载一次本地模型
                </span>
              ) : (
                <span>点击任意时间码跳转预览；修改译文后可按需单句或批量重配</span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {unsavedPatches.length > 0 && (
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => void handleSave()}
                  className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1 text-[12.5px] font-medium text-white transition disabled:opacity-50"
                  style={{ background: "var(--accent)" }}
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
                  className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1 text-[12.5px] font-medium transition disabled:opacity-45"
                  style={{
                    background: "var(--warning-soft)",
                    color: "var(--warning)",
                    border: "1px solid rgba(234, 134, 0, 0.25)",
                  }}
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
                  className="flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1 text-[12px] font-medium transition disabled:opacity-45"
                  style={{
                    background: "var(--bg-subtle)",
                    color: "var(--text-primary)",
                  }}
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
      <div className="space-y-2.5 pb-8">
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
              className="apple-card relative overflow-hidden rounded-2xl p-3.5 transition"
              style={{
                borderColor: isCurrent
                  ? "var(--accent)"
                  : isUnsaved
                    ? "var(--accent-ring)"
                    : "var(--border-subtle)",
                boxShadow: isCurrent ? "0 0 0 2px var(--accent-soft)" : undefined,
              }}
            >
              {/* Active playback accent indicator bar */}
              {isCurrent && (
                <div
                  className="absolute inset-y-2.5 left-0 w-[3px] rounded-r-full"
                  style={{ background: "var(--accent)" }}
                />
              )}

              {/* Segment Header Row */}
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className="tabular-nums text-[11.5px] font-semibold"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    #{String(seg.index).padStart(2, "0")}
                  </span>

                  <button
                    type="button"
                    onClick={() => onSeekTo(startT)}
                    className="tabular-nums cursor-pointer rounded-full px-2.5 py-0.5 text-[11.5px] font-medium transition hover:opacity-80"
                    style={{
                      background: isCurrent ? "var(--accent-soft)" : "var(--bg-subtle)",
                      color: isCurrent ? "var(--accent)" : "var(--text-secondary)",
                    }}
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
                      className="cursor-pointer rounded-full px-2.5 py-0.5 text-[11.5px] font-medium outline-none"
                      style={{
                        background: "var(--bg-canvas)",
                        border: "1px solid var(--border-subtle)",
                        color: "var(--text-secondary)",
                      }}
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
                      className="tabular-nums inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium"
                      style={{
                        background: isFast ? "var(--warning-soft)" : "var(--success-soft)",
                        color: isFast ? "var(--warning)" : "var(--success)",
                      }}
                      title={
                        isFast
                          ? "译文相对原声窗口略长，可适当精简英文用词降低语速"
                          : "语速自然适中"
                      }
                    >
                      {isFast && <AlertTriangle className="h-3 w-3" />}
                      {speedRatio.toFixed(2)}x
                    </span>
                  )}

                  {isUnsaved && (
                    <span
                      className="rounded-full px-2 py-0.5 text-[10.5px] font-medium"
                      style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                    >
                      未保存
                    </span>
                  )}
                  {!isUnsaved && isDirty && (
                    <span
                      className="rounded-full px-2 py-0.5 text-[10.5px] font-medium"
                      style={{ background: "var(--warning-soft)", color: "var(--warning)" }}
                    >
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
                      className="flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[11.5px] font-medium transition"
                      style={{
                        background: isClipPlaying ? "var(--accent)" : "var(--bg-subtle)",
                        color: isClipPlaying ? "#ffffff" : "var(--text-primary)",
                      }}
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
                      className="flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[11.5px] font-medium transition disabled:opacity-40"
                      style={{
                        background: isDirty || isUnsaved ? "var(--accent-soft)" : "var(--bg-canvas)",
                        color: isDirty || isUnsaved ? "var(--accent)" : "var(--text-secondary)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      {isDirty || isUnsaved ? (
                        <RefreshCw className="h-3 w-3" />
                      ) : (
                        <Check className="h-3 w-3 opacity-60" />
                      )}
                      <span>重配此句</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Editable Source & Target Lines */}
              <div className="space-y-2">
                <div className="flex items-start gap-2.5">
                  <span
                    className="mt-2 w-8 shrink-0 text-[11px] font-medium"
                    style={{ color: "var(--text-tertiary)" }}
                  >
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
                    className="apple-input w-full rounded-xl px-3 py-1.5 text-[13px] leading-relaxed"
                    style={{ background: "var(--bg-canvas)", color: "var(--text-secondary)" }}
                  />
                </div>

                {hasTranslation && (
                  <div className="flex items-start gap-2.5">
                    <span
                      className="mt-2 w-8 shrink-0 text-[11px] font-medium"
                      style={{ color: "var(--accent)" }}
                    >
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
                      className="apple-input w-full rounded-xl px-3 py-1.5 text-[13.5px] font-medium leading-relaxed"
                    />
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {filtered.length === 0 && (
          <div
            className="rounded-2xl py-12 text-center text-[13px]"
            style={{ color: "var(--text-tertiary)" }}
          >
            没有符合当前筛选条件的台词
          </div>
        )}
      </div>
    </div>
  );
}
