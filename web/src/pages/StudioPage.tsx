import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  FileText,
  FolderOpen,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Terminal,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { SegmentPatchItem, StageId, SubtitleStyle } from "../api/types";
import { JobLogsPanel } from "../components/JobLogsPanel";
import {
  type MediaPreviewHandle,
  MediaPreviewPlayer,
} from "../components/MediaPreviewPlayer";
import { PipelineStepper } from "../components/PipelineStepper";
import { RenderSettingsPanel } from "../components/RenderSettingsPanel";
import { ReviewSegmentsPanel } from "../components/ReviewSegmentsPanel";
import { SegmentedControl } from "../components/SegmentedControl";
import { SpeakersGlossaryPanel } from "../components/SpeakersGlossaryPanel";
import { useAppStore } from "../store/useAppStore";
import { formatCostCny, formatDurationCompact, languagePairBadge } from "../utils/format";

interface StudioPageProps {
  projectId: string;
}

export function StudioPage({ projectId }: StudioPageProps) {
  const queryClient = useQueryClient();
  const jobs = useAppStore((s) => s.jobs);
  const pushToast = useAppStore((s) => s.pushToast);

  const playerRef = useRef<MediaPreviewHandle>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [activeTab, setActiveTab] = useState<"review" | "render" | "logs">("review");

  // Local WYSIWYG render settings draft
  const [styleDraft, setStyleDraft] = useState<SubtitleStyle | null>(null);
  const [bilingualDraft, setBilingualDraft] = useState<boolean>(false);
  const [boxBackdropDraft, setBoxBackdropDraft] = useState<boolean>(false);
  const [burnDraft, setBurnDraft] = useState<boolean>(false);
  const [bitrateDraft, setBitrateDraft] = useState<string>("");
  const [savingRender, setSavingRender] = useState(false);

  const { data: detail, isLoading: loadingDetail } = useQuery({
    queryKey: ["project", projectId],
    queryFn: () => api.getProject(projectId),
  });

  const { data: review } = useQuery({
    queryKey: ["review", projectId],
    queryFn: () => api.getReview(projectId),
  });

  // Sync render draft when review loads
  useEffect(() => {
    if (!review) return;
    setStyleDraft(review.subtitle_style);
    setBilingualDraft(review.bilingual);
    setBoxBackdropDraft(review.box_backdrop);
    setBurnDraft(review.burn_subtitles);
    setBitrateDraft(review.video_bitrate ?? "");
  }, [review]);

  // Global Spacebar play/pause when not typing in an input/textarea
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || tag === "button") {
        return;
      }
      e.preventDefault();
      playerRef.current?.togglePlay();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const projectJobs = useMemo(
    () => jobs.filter((j) => j.project_id === projectId),
    [jobs, projectId],
  );
  const activeJob = projectJobs.find((j) => j.status === "running" || j.status === "queued") ?? null;
  const isBusy = Boolean(activeJob);

  const invalidate = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ["project", projectId] }),
      queryClient.invalidateQueries({ queryKey: ["review", projectId] }),
      queryClient.invalidateQueries({ queryKey: ["projects"] }),
    ]);
  };

  const handleStartPipeline = async (stopAfter: StageId | null = null) => {
    try {
      const stale = (detail?.stale_stages ?? []) as StageId[];
      await api.startJob(projectId, {
        kind: "run_pipeline",
        resume: true,
        stop_after: stopAfter,
        force_stages: stale,
      });
      pushToast(stopAfter ? "已启动至审校节点" : "已加入本地流水线执行队列", "info");
      setActiveTab("logs");
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "启动失败", "error");
    }
  };

  const handleCancelActive = async (jobId: string) => {
    try {
      await api.cancelJob(jobId);
      pushToast("正在停止任务并释放内存…", "info");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "取消任务失败", "error");
    }
  };

  const handleSavePatches = async (patches: SegmentPatchItem[]) => {
    try {
      await api.patchSegments(projectId, patches);
      pushToast(`已保存 ${patches.length} 条台词修改`, "success");
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "保存失败", "error");
    }
  };

  const handleRedubSegments = async (segmentIds: string[], autoRemixRender: boolean) => {
    try {
      await api.startJob(projectId, {
        kind: "redub_segments",
        segment_ids: segmentIds,
        auto_remix_render: autoRemixRender,
      });
      pushToast(
        autoRemixRender
          ? `正在批量重配 ${segmentIds.length} 句并自动更新成片…`
          : `正在重新合成所选 ${segmentIds.length} 句配音…`,
        "info",
      );
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "启动局部重配失败", "error");
    }
  };

  const handleRemixAndRender = async () => {
    try {
      await api.startJob(projectId, { kind: "remix_and_render" });
      pushToast("已开始重新混音并渲染成片", "info");
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "启动混音失败", "error");
    }
  };

  const handleSaveSpeakers = async (names: Record<string, string>) => {
    try {
      await api.patchSpeakers(projectId, names);
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "保存说话人名称失败", "error");
    }
  };

  const handleSaveGlossary = async (glossary: Record<string, string>) => {
    try {
      await api.patchGlossary(projectId, glossary);
      pushToast("术语表已更新", "success");
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "保存术语表失败", "error");
    }
  };

  const handleRetranslate = async () => {
    try {
      await api.startJob(projectId, { kind: "retranslate" });
      pushToast("正在用最新术语表重新翻译…", "info");
      setActiveTab("logs");
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "启动重译失败", "error");
    }
  };

  const handleSaveAndRerender = async () => {
    if (!styleDraft) return;
    setSavingRender(true);
    try {
      await api.patchRenderSettings(projectId, {
        bilingual: bilingualDraft,
        box_backdrop: burnDraft ? boxBackdropDraft : false,
        burn_subtitles: burnDraft,
        video_bitrate: bitrateDraft,
        subtitle_style: styleDraft,
      });
      await api.startJob(projectId, { kind: "rerender" });
      pushToast("已保存字幕样式并开始重新渲染成片", "success");
      await invalidate();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "渲染启动失败", "error");
    } finally {
      setSavingRender(false);
    }
  };

  if (loadingDetail || !detail) {
    return (
      <div className="mx-auto max-w-[1600px] px-5 py-12">
        <div className="apple-card h-20 animate-pulse rounded-2xl" />
      </div>
    );
  }

  const hasRemainingStages = detail.stages.some(
    (s) => s.status === "pending" || s.status === "stale" || s.status === "failed",
  );
  const isPausedAfterTranslate =
    review?.has_translation && !review?.has_dub && detail.config.solution !== "sub";

  const activeStyle: SubtitleStyle = styleDraft ?? {
    font_name: "Arial",
    font_size_1080p: 54,
    primary_color: "&H00FFFFFF",
    outline_color: "&H00000000",
    back_color: "&H64000000",
    outline_width: 2.5,
    shadow_depth: 1.5,
    margin_v_ratio: 0.06,
    bilingual: false,
    max_lines: 2,
  };

  return (
    <div className="mx-auto w-full max-w-[1600px] space-y-4 px-5 py-4">
      {/* Top Pipeline Status & Action Bar */}
      <div className="apple-card flex flex-col gap-3 rounded-2xl px-4 py-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 flex-1">
            <PipelineStepper
              stages={detail.stages}
              onSelectStage={(sid) => {
                if (sid === "08_render") setActiveTab("render");
                else if (sid === "03_transcribe" || sid === "04_translate" || sid === "05_dub" || sid === "06_mix") {
                  setActiveTab("review");
                } else {
                  setActiveTab("logs");
                }
              }}
            />
          </div>

          <div className="flex shrink-0 items-center gap-2.5">
            <span
              className="tabular-nums rounded-full px-2.5 py-0.5 text-[11.5px] font-medium"
              style={{
                background: "var(--accent-soft)",
                color: "var(--accent)",
              }}
            >
              {languagePairBadge(
                review?.source_lang ?? detail.config.source_lang,
                review?.target_lang ?? detail.config.target_lang,
              )}
            </span>
            <span
              className="tabular-nums hidden text-[12px] xl:inline"
              style={{ color: "var(--text-tertiary)" }}
            >
              累计 {formatDurationCompact(detail.total_elapsed_sec)} ·{" "}
              {formatCostCny(detail.estimated_cost_cny)}
            </span>

            <button
              type="button"
              onClick={() => void api.revealPath(detail.dir_path)}
              title="在 Finder 中打开项目文件夹"
              className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full transition"
              style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
            >
              <FolderOpen className="h-4 w-4" />
            </button>

            {activeJob ? (
              <button
                type="button"
                onClick={() => void handleCancelActive(activeJob.job_id)}
                className="flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-1.5 text-[13px] font-medium"
                style={{ background: "var(--danger-soft)", color: "var(--danger)" }}
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                <span>停止当前任务</span>
              </button>
            ) : detail.dirty_dub_count > 0 && review?.has_dub ? (
              <button
                type="button"
                onClick={() => void handleRedubSegments(detail.dirty_dub_segment_ids, true)}
                className="flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-1.5 text-[13px] font-medium text-white transition active:scale-[0.98]"
                style={{
                  background: "var(--accent)",
                  boxShadow: "0 2px 8px rgba(0, 113, 227, 0.28)",
                }}
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>重配已改 {detail.dirty_dub_count} 句并出片</span>
              </button>
            ) : hasRemainingStages ? (
              <button
                type="button"
                onClick={() => void handleStartPipeline(null)}
                className="flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-1.5 text-[13px] font-medium text-white transition active:scale-[0.98]"
                style={{
                  background: "var(--accent)",
                  boxShadow: "0 2px 8px rgba(0, 113, 227, 0.28)",
                }}
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                <span>
                  {isPausedAfterTranslate
                    ? "继续配音与成片"
                    : detail.completed_stages > 0
                      ? "继续执行后续步骤"
                      : "开始运行流水线"}
                </span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void handleStartPipeline(null)}
                className="flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-1.5 text-[13px] font-medium transition"
                style={{
                  background: "var(--bg-subtle)",
                  color: "var(--text-primary)",
                }}
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>重新检查 / 导出</span>
              </button>
            )}
          </div>
        </div>

        {/* Live Progress Strip When Running */}
        {activeJob && (
          <div
            className="flex items-center gap-3 pt-2.5 text-[12px]"
            style={{ borderTop: "1px solid var(--border-subtle)" }}
          >
            <span
              className="animate-pulse-dot h-2 w-2 shrink-0 rounded-full"
              style={{ background: "var(--accent)" }}
            />
            <span className="truncate font-medium" style={{ color: "var(--accent)" }}>
              {activeJob.message}
            </span>
            <div
              className="h-1.5 max-w-[260px] flex-1 overflow-hidden rounded-full"
              style={{ background: "var(--bg-subtle)" }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${Math.max(4, Math.round(activeJob.progress * 100))}%`,
                  background: "var(--accent)",
                }}
              />
            </div>
            <span className="tabular-nums font-medium" style={{ color: "var(--text-secondary)" }}>
              {Math.round(activeJob.progress * 100)}%
            </span>
          </div>
        )}
      </div>

      {/* Main Split Workbench (Left Sticky Preview + Right Review/Render/Logs) */}
      <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-12">
        {/* Left Column: Video Preview + Speakers & Glossary */}
        <div className="space-y-4 lg:sticky lg:top-[72px] lg:col-span-5">
          <MediaPreviewPlayer
            ref={playerRef}
            tracks={review?.media_tracks ?? detail.media_tracks}
            segments={review?.segments ?? []}
            subtitleStyle={activeStyle}
            bilingual={bilingualDraft}
            boxBackdrop={burnDraft && boxBackdropDraft}
            finalVideoHasBurnedSubs={Boolean(review?.rendered_burn_subtitles)}
            width={detail.width}
            height={detail.height}
            currentTime={currentTime}
            onTimeUpdate={setCurrentTime}
          />

          <SpeakersGlossaryPanel
            speakers={review?.speakers ?? []}
            glossary={review?.glossary ?? detail.config.glossary}
            sourceLang={review?.source_lang ?? detail.config.source_lang}
            targetLang={review?.target_lang ?? detail.config.target_lang}
            hasTranscript={Boolean(review?.has_transcript)}
            isBusy={isBusy}
            onSaveSpeakers={handleSaveSpeakers}
            onSaveGlossary={handleSaveGlossary}
            onRetranslate={handleRetranslate}
          />
        </div>

        {/* Right Column: Segmented Tabs */}
        <div className="space-y-3.5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <SegmentedControl
              value={activeTab}
              onChange={setActiveTab}
              options={[
                {
                  value: "review",
                  label: "文本与配音审校",
                  icon: <FileText className="h-3.5 w-3.5" strokeWidth={1.8} />,
                  badge: review?.segments.length ?? 0,
                },
                {
                  value: "render",
                  label: "字幕样式与导出",
                  icon: <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={1.8} />,
                },
                {
                  value: "logs",
                  label: "运行日志与产物",
                  icon: <Terminal className="h-3.5 w-3.5" strokeWidth={1.8} />,
                  badge: activeJob ? "运行中" : undefined,
                },
              ]}
            />

            <span className="hidden text-[11.5px] sm:inline" style={{ color: "var(--text-tertiary)" }}>
              空格键 播放/暂停 · ⌘S 保存修改
            </span>
          </div>

          {activeTab === "review" && (
            <ReviewSegmentsPanel
              segments={review?.segments ?? []}
              speakers={review?.speakers ?? []}
              dirtyDubIds={review?.dirty_dub_segment_ids ?? []}
              hasDub={Boolean(review?.has_dub)}
              hasTranslation={Boolean(review?.has_translation)}
              isBusy={isBusy}
              currentTime={currentTime}
              onSeekTo={(sec) => playerRef.current?.seekTo(sec, true)}
              onSavePatches={handleSavePatches}
              onRedubSegments={handleRedubSegments}
              onRemixAndRender={handleRemixAndRender}
            />
          )}

          {activeTab === "render" && (
            <RenderSettingsPanel
              style={activeStyle}
              bilingual={bilingualDraft}
              boxBackdrop={boxBackdropDraft}
              burnSubtitles={burnDraft}
              videoBitrate={bitrateDraft}
              finalVideoPath={
                detail.stages.find((s) => s.stage_id === "08_render")?.artifact_paths[0] ?? null
              }
              srtPath={review?.media_tracks.srt_path ?? detail.media_tracks.srt_path ?? null}
              isBusy={isBusy}
              saving={savingRender}
              onChange={(patch) => {
                if (patch.style !== undefined) setStyleDraft(patch.style);
                if (patch.bilingual !== undefined) setBilingualDraft(patch.bilingual);
                if (patch.boxBackdrop !== undefined) setBoxBackdropDraft(patch.boxBackdrop);
                if (patch.burnSubtitles !== undefined) setBurnDraft(patch.burnSubtitles);
                if (patch.videoBitrate !== undefined) setBitrateDraft(patch.videoBitrate);
              }}
              onSaveAndRerender={handleSaveAndRerender}
              onRevealOutput={() => {
                const p =
                  detail.stages.find((s) => s.stage_id === "08_render")?.artifact_paths[0] ??
                  detail.dir_path;
                void api.revealPath(p);
              }}
              onRevealSrt={() => {
                const srt = review?.media_tracks.srt_path ?? detail.media_tracks.srt_path;
                if (srt) void api.revealPath(srt);
              }}
            />
          )}

          {activeTab === "logs" && (
            <JobLogsPanel
              projectDir={detail.dir_path}
              stages={detail.stages}
              projectJobs={projectJobs}
              onCancelJob={handleCancelActive}
              onRevealPath={(p) => void api.revealPath(p)}
            />
          )}
        </div>
      </div>
    </div>
  );
}
