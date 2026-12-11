import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Save,
  Trash2,
  Users,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { SpeakerView } from "../api/types";
import { languageLabel } from "../utils/format";

interface SpeakersGlossaryPanelProps {
  speakers: SpeakerView[];
  glossary: Record<string, string>;
  sourceLang?: string;
  targetLang?: string;
  hasTranscript: boolean;
  isBusy: boolean;
  onSaveSpeakers: (names: Record<string, string>) => Promise<void>;
  onSaveGlossary: (glossary: Record<string, string>) => Promise<void>;
  onRetranslate: () => Promise<void>;
}

export function SpeakersGlossaryPanel({
  speakers,
  glossary,
  sourceLang,
  targetLang,
  hasTranscript,
  isBusy,
  onSaveSpeakers,
  onSaveGlossary,
  onRetranslate,
}: SpeakersGlossaryPanelProps) {
  const [speakersOpen, setSpeakersOpen] = useState(true);
  const [glossaryOpen, setGlossaryOpen] = useState(false);

  const [nameDrafts, setNameDrafts] = useState<Record<string, string>>({});
  const [rows, setRows] = useState<{ src: string; tgt: string }[]>([]);
  const [playingSpk, setPlayingSpk] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    setNameDrafts(Object.fromEntries(speakers.map((s) => [s.speaker_id, s.display_name])));
  }, [speakers]);

  useEffect(() => {
    setRows(Object.entries(glossary).map(([src, tgt]) => ({ src, tgt })));
  }, [glossary]);

  useEffect(() => {
    return () => {
      audioRef.current?.pause();
    };
  }, []);

  const togglePlayRef = (sp: SpeakerView) => {
    if (!sp.ref_audio_url) return;
    if (playingSpk === sp.speaker_id) {
      audioRef.current?.pause();
      setPlayingSpk(null);
      return;
    }
    if (!audioRef.current) {
      audioRef.current = new Audio();
      audioRef.current.onended = () => setPlayingSpk(null);
      audioRef.current.onerror = () => setPlayingSpk(null);
    }
    audioRef.current.src = sp.ref_audio_url;
    setPlayingSpk(sp.speaker_id);
    void audioRef.current.play().catch(() => setPlayingSpk(null));
  };

  const handleSaveGlossaryClick = async (triggerRetranslate: boolean) => {
    const next: Record<string, string> = {};
    for (const r of rows) {
      if (r.src.trim() && r.tgt.trim()) {
        next[r.src.trim()] = r.tgt.trim();
      }
    }
    await onSaveGlossary(next);
    if (triggerRetranslate) {
      await onRetranslate();
    }
  };

  return (
    <div className="space-y-3">
      {/* Speakers Accordion Card */}
      <div className="apple-card overflow-hidden rounded-2xl">
        <button
          type="button"
          onClick={() => setSpeakersOpen((v) => !v)}
          className="flex w-full cursor-pointer items-center justify-between px-4 py-3 text-left"
        >
          <div className="flex items-center gap-2">
            <Users className="h-4 w-4" style={{ color: "var(--accent)" }} strokeWidth={1.8} />
            <span className="text-[13px] font-semibold">说话人与参考音色</span>
            <span
              className="tabular-nums rounded-full px-2 py-0.5 text-[11px]"
              style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
            >
              {speakers.length}
            </span>
          </div>
          {speakersOpen ? (
            <ChevronUp className="h-4 w-4 opacity-60" />
          ) : (
            <ChevronDown className="h-4 w-4 opacity-60" />
          )}
        </button>

        {speakersOpen && (
          <div
            className="space-y-2.5 px-4 pt-2 pb-3.5"
            style={{ borderTop: "1px solid var(--border-subtle)" }}
          >
            {speakers.length === 0 ? (
              <p className="py-2 text-[12px]" style={{ color: "var(--text-tertiary)" }}>
                完成 03 转写与分轨后，可在此试听每位说话人的克隆参考样本并设置备注名。
              </p>
            ) : (
              <>
                {speakers.map((sp) => {
                  const isPlaying = playingSpk === sp.speaker_id;
                  return (
                    <div
                      key={sp.speaker_id}
                      className="flex items-center gap-2.5 rounded-xl p-2"
                      style={{
                        background: "var(--bg-canvas)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <button
                        type="button"
                        disabled={!sp.has_ref_audio}
                        onClick={() => togglePlayRef(sp)}
                        title="试听提取的说话人参考音色"
                        className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full transition disabled:opacity-35"
                        style={{
                          background: isPlaying ? "var(--accent)" : "var(--bg-surface)",
                          color: isPlaying ? "#ffffff" : "var(--text-primary)",
                          border: "1px solid var(--border-subtle)",
                        }}
                      >
                        {isPlaying ? (
                          <Pause className="h-3 w-3 fill-current" />
                        ) : (
                          <Play className="ml-0.5 h-3 w-3 fill-current" />
                        )}
                      </button>

                      <input
                        type="text"
                        value={nameDrafts[sp.speaker_id] ?? sp.display_name}
                        onChange={(e) =>
                          setNameDrafts((prev) => ({ ...prev, [sp.speaker_id]: e.target.value }))
                        }
                        onBlur={() => void onSaveSpeakers(nameDrafts)}
                        className="apple-input min-w-0 flex-1 rounded-lg px-2.5 py-1 text-[12.5px] font-medium"
                        placeholder={sp.speaker_id}
                      />

                      <div
                        className="tabular-nums shrink-0 text-right text-[11px]"
                        style={{ color: "var(--text-tertiary)" }}
                      >
                        <div>{sp.segment_count} 句</div>
                        {sp.duration_sec != null && <div>参考 {sp.duration_sec.toFixed(1)}s</div>}
                      </div>
                    </div>
                  );
                })}
              </>
            )}
          </div>
        )}
      </div>

      {/* Glossary Accordion Card */}
      <div className="apple-card overflow-hidden rounded-2xl">
        <button
          type="button"
          onClick={() => setGlossaryOpen((v) => !v)}
          className="flex w-full cursor-pointer items-center justify-between px-4 py-3 text-left"
        >
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4" style={{ color: "var(--accent)" }} strokeWidth={1.8} />
            <span className="text-[13px] font-semibold">全局术语表</span>
            <span
              className="tabular-nums rounded-full px-2 py-0.5 text-[11px]"
              style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
            >
              {rows.length}
            </span>
          </div>
          {glossaryOpen ? (
            <ChevronUp className="h-4 w-4 opacity-60" />
          ) : (
            <ChevronDown className="h-4 w-4 opacity-60" />
          )}
        </button>

        {glossaryOpen && (
          <div
            className="space-y-2.5 px-4 pt-2.5 pb-3.5"
            style={{ borderTop: "1px solid var(--border-subtle)" }}
          >
            <div className="max-h-[200px] space-y-1.5 overflow-y-auto pr-0.5">
              {rows.map((row, idx) => (
                <div key={idx} className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={row.src}
                    onChange={(e) =>
                      setRows((prev) =>
                        prev.map((r, i) => (i === idx ? { ...r, src: e.target.value } : r)),
                      )
                    }
                    placeholder={sourceLang ? `${languageLabel(sourceLang)}原词` : "原词"}
                    className="apple-input w-0 flex-1 rounded-lg px-2.5 py-1 text-[12px]"
                  />
                  <span className="text-xs opacity-40">→</span>
                  <input
                    type="text"
                    value={row.tgt}
                    onChange={(e) =>
                      setRows((prev) =>
                        prev.map((r, i) => (i === idx ? { ...r, tgt: e.target.value } : r)),
                      )
                    }
                    placeholder={targetLang ? `${languageLabel(targetLang)}译名` : "固定译名"}
                    className="apple-input w-0 flex-1 rounded-lg px-2.5 py-1 text-[12px]"
                  />
                  <button
                    type="button"
                    onClick={() => setRows((prev) => prev.filter((_, i) => i !== idx))}
                    className="cursor-pointer rounded-lg p-1 opacity-55 hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
              {rows.length === 0 && (
                <p className="py-1 text-[12px]" style={{ color: "var(--text-tertiary)" }}>
                  尚未添加自定义术语。
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <button
                type="button"
                onClick={() => setRows((prev) => [...prev, { src: "", tgt: "" }])}
                className="flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[12px] font-medium"
                style={{ background: "var(--bg-subtle)", color: "var(--text-primary)" }}
              >
                <Plus className="h-3 w-3" />
                新增
              </button>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleSaveGlossaryClick(false)}
                  className="flex cursor-pointer items-center gap-1 rounded-full px-3 py-1 text-[12px] font-medium"
                  style={{ background: "var(--bg-subtle)", color: "var(--text-primary)" }}
                >
                  <Save className="h-3 w-3" />
                  保存
                </button>
                {hasTranscript && (
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => void handleSaveGlossaryClick(true)}
                    className="flex cursor-pointer items-center gap-1 rounded-full px-3 py-1 text-[12px] font-medium text-white disabled:opacity-45"
                    style={{ background: "var(--accent)" }}
                  >
                    <RefreshCw className="h-3 w-3" />
                    保存并重译
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
