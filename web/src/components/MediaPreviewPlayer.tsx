import {
  Captions,
  Film,
  Maximize2,
  Pause,
  Play,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import type { MediaTracksInfo, ReviewSegment, SubtitleStyle } from "../api/types";
import { formatTimecode } from "../utils/format";
import { SegmentedControl } from "./SegmentedControl";

export type VideoTrackKey = "source" | "clean" | "final";
export type AudioTrackKey = "embedded" | "source_audio" | "vocals" | "bgm" | "dubbed_audio";

export interface MediaPreviewHandle {
  seekTo: (sec: number, autoPlay?: boolean) => void;
  togglePlay: () => void;
}

interface MediaPreviewPlayerProps {
  tracks: MediaTracksInfo;
  segments: ReviewSegment[];
  subtitleStyle: SubtitleStyle;
  bilingual: boolean;
  boxBackdrop: boolean;
  finalVideoHasBurnedSubs?: boolean;
  width?: number | null;
  height?: number | null;
  currentTime: number;
  onTimeUpdate: (sec: number) => void;
}

export const MediaPreviewPlayer = forwardRef<MediaPreviewHandle, MediaPreviewPlayerProps>(
  function MediaPreviewPlayer(
    {
      tracks,
      segments,
      subtitleStyle,
      bilingual,
      boxBackdrop,
      finalVideoHasBurnedSubs = false,
      width,
      height,
      currentTime,
      onTimeUpdate,
    },
    ref,
  ) {
    const videoRef = useRef<HTMLVideoElement>(null);
    const extAudioRef = useRef<HTMLAudioElement>(null);
    const pendingSeekRef = useRef<{ time: number; play: boolean } | null>(null);

    const defaultVideoTrack: VideoTrackKey = tracks.final_video
      ? "final"
      : tracks.clean_video
        ? "clean"
        : "source";

    const [videoTrack, setVideoTrack] = useState<VideoTrackKey>(defaultVideoTrack);
    const [audioTrack, setAudioTrack] = useState<AudioTrackKey>("embedded");
    const [showSubOverlay, setShowSubOverlay] = useState(
      defaultVideoTrack !== "final" || !finalVideoHasBurnedSubs,
    );
    const [isPlaying, setIsPlaying] = useState(false);
    const [duration, setDuration] = useState(0);
    const [muted, setMuted] = useState(false);

    // Sync subtitle overlay visibility when final video burn mode changes
    useEffect(() => {
      if (videoTrack === "final") {
        setShowSubOverlay(!finalVideoHasBurnedSubs);
      }
    }, [finalVideoHasBurnedSubs, videoTrack]);

    // Keep track selection valid when artifacts appear/change
    useEffect(() => {
      if (videoTrack === "final" && !tracks.final_video) {
        setVideoTrack(tracks.clean_video ? "clean" : "source");
      } else if (videoTrack === "clean" && !tracks.clean_video) {
        setVideoTrack(tracks.final_video ? "final" : "source");
      }
    }, [tracks.final_video, tracks.clean_video, videoTrack]);

    const videoSrc =
      videoTrack === "final"
        ? tracks.final_video
        : videoTrack === "clean"
          ? tracks.clean_video
          : tracks.source_video;

    const extAudioSrc =
      audioTrack === "dubbed_audio"
        ? tracks.dubbed_audio
        : audioTrack === "vocals"
          ? tracks.vocals
          : audioTrack === "bgm"
            ? tracks.bgm
            : audioTrack === "source_audio"
              ? tracks.source_audio
              : null;

    const useExternalAudio = Boolean(extAudioSrc);

    useImperativeHandle(ref, () => ({
      seekTo: (sec: number, autoPlay = true) => {
        const v = videoRef.current;
        const a = extAudioRef.current;
        if (!v) return;
        const clamped = Math.max(0, Math.min(sec, v.duration || sec));
        v.currentTime = clamped;
        onTimeUpdate(clamped);
        if (a && useExternalAudio) {
          a.currentTime = clamped;
        }
        if (autoPlay) {
          void v.play().catch(() => {});
          if (a && useExternalAudio) {
            void a.play().catch(() => {});
          }
        }
      },
      togglePlay: () => {
        const v = videoRef.current;
        if (!v) return;
        if (v.paused) {
          void v.play().catch(() => {});
        } else {
          v.pause();
        }
      },
    }));

    // Sync mute / external audio playback with video element
    useEffect(() => {
      const v = videoRef.current;
      const a = extAudioRef.current;
      if (!v) return;
      v.muted = muted || useExternalAudio;
      if (a) {
        a.muted = muted;
        if (useExternalAudio) {
          if (Math.abs(a.currentTime - v.currentTime) > 0.12) {
            a.currentTime = v.currentTime;
          }
          if (!v.paused) {
            void a.play().catch(() => {});
          } else {
            a.pause();
          }
        } else {
          a.pause();
        }
      }
    }, [muted, useExternalAudio, extAudioSrc]);

    const handleSwitchVideoTrack = (next: VideoTrackKey) => {
      const v = videoRef.current;
      if (v) {
        pendingSeekRef.current = { time: v.currentTime, play: !v.paused };
      }
      setVideoTrack(next);
      // Avoid double subtitles on burned final video; keep overlay on external-sub final video
      if (next === "final") {
        setShowSubOverlay(!finalVideoHasBurnedSubs);
      } else {
        setShowSubOverlay(true);
      }
    };

    const handleVideoLoadedMeta = () => {
      const v = videoRef.current;
      if (!v) return;
      setDuration(v.duration || 0);
      if (pendingSeekRef.current) {
        const { time, play } = pendingSeekRef.current;
        pendingSeekRef.current = null;
        v.currentTime = Math.min(time, v.duration || time);
        if (play) {
          void v.play().catch(() => {});
        }
      }
    };

    const handlePlayPause = () => {
      const v = videoRef.current;
      if (!v) return;
      if (v.paused) {
        void v.play().catch(() => {});
      } else {
        v.pause();
      }
    };

    const activeSegment = useMemo(() => {
      for (const s of segments) {
        const st = s.aligned_start_sec ?? s.start_sec;
        const ed = s.aligned_end_sec ?? s.end_sec;
        if (currentTime >= st && currentTime <= ed) {
          return s;
        }
      }
      return null;
    }, [segments, currentTime]);

    const isPortrait = Boolean(width && height && height > width);
    const previewFontPx = Math.max(
      12,
      Math.min(22, Math.round((subtitleStyle.font_size_1080p / 54) * (isPortrait ? 14 : 16))),
    );
    const marginBottomPct = Math.round((subtitleStyle.margin_v_ratio || 0.06) * 100);

    return (
      <div className="apple-card overflow-hidden rounded-2xl">
        {/* Video Canvas (Always Neutral Cinema Dark) */}
        <div
          className="relative flex w-full items-center justify-center overflow-hidden bg-[#0c0d10]"
          style={{ aspectRatio: isPortrait ? "4 / 5" : "16 / 9", maxHeight: "420px" }}
        >
          {videoSrc ? (
            <video
              ref={videoRef}
              key={videoSrc}
              src={videoSrc}
              playsInline
              preload="metadata"
              onLoadedMetadata={handleVideoLoadedMeta}
              onTimeUpdate={() => {
                const v = videoRef.current;
                if (!v) return;
                onTimeUpdate(v.currentTime);
                const a = extAudioRef.current;
                if (a && useExternalAudio && Math.abs(a.currentTime - v.currentTime) > 0.25) {
                  a.currentTime = v.currentTime;
                }
              }}
              onPlay={() => {
                setIsPlaying(true);
                const v = videoRef.current;
                const a = extAudioRef.current;
                if (v && a && useExternalAudio) {
                  a.currentTime = v.currentTime;
                  void a.play().catch(() => {});
                }
              }}
              onPause={() => {
                setIsPlaying(false);
                extAudioRef.current?.pause();
              }}
              onSeeking={() => {
                const v = videoRef.current;
                const a = extAudioRef.current;
                if (v && a && useExternalAudio) {
                  a.currentTime = v.currentTime;
                }
              }}
              onClick={handlePlayPause}
              className="h-full w-full cursor-pointer object-contain"
            />
          ) : (
            <div className="flex flex-col items-center gap-2 text-zinc-500">
              <Film className="h-8 w-8 opacity-60" strokeWidth={1.5} />
              <span className="text-xs">暂无可预览的视频画面</span>
            </div>
          )}

          {/* Hidden synchronized alternate audio track */}
          {extAudioSrc && (
            <audio
              ref={extAudioRef}
              key={extAudioSrc}
              src={extAudioSrc}
              preload="auto"
              onLoadedMetadata={() => {
                const v = videoRef.current;
                const a = extAudioRef.current;
                if (v && a) {
                  a.currentTime = v.currentTime;
                  if (!v.paused) void a.play().catch(() => {});
                }
              }}
            />
          )}

          {/* Live WYSIWYG Subtitle Overlay */}
          {showSubOverlay && activeSegment && (activeSegment.translated_text || activeSegment.source_text) && (
            <div
              className="pointer-events-none absolute inset-x-4 flex justify-center text-center"
              style={{ bottom: `${Math.max(4, Math.min(28, marginBottomPct))}%` }}
            >
              <div
                className="max-w-[92%] rounded-lg px-3 py-1.5 leading-snug text-white"
                style={{
                  background: boxBackdrop ? "rgba(0, 0, 0, 0.68)" : "transparent",
                  textShadow: boxBackdrop
                    ? "none"
                    : "0 1px 4px rgba(0,0,0,0.95), 0 0 2px rgba(0,0,0,0.95)",
                }}
              >
                <div style={{ fontSize: `${previewFontPx}px`, fontWeight: 600 }}>
                  {activeSegment.translated_text || activeSegment.source_text}
                </div>
                {bilingual && activeSegment.translated_text && activeSegment.source_text && (
                  <div
                    className="mt-0.5 text-[#ffe9b3]"
                    style={{ fontSize: `${Math.max(11, Math.round(previewFontPx * 0.78))}px` }}
                  >
                    {activeSegment.source_text}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Subtle Top-Right Track Indicator */}
          {videoSrc && (
            <div className="pointer-events-none absolute top-3 right-3 flex items-center gap-1.5">
              {useExternalAudio && (
                <span className="rounded-full bg-black/60 px-2.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-md">
                  独立音轨盲听中
                </span>
              )}
              {showSubOverlay && (
                <span className="rounded-full bg-black/55 px-2.5 py-0.5 text-[11px] font-medium text-white/90 backdrop-blur-md">
                  字幕实时预览
                </span>
              )}
            </div>
          )}
        </div>

        {/* Playback Controls + Scrubber */}
        <div className="space-y-3 p-3.5">
          <div className="flex items-center gap-3">
            <button
              type="button"
              disabled={!videoSrc}
              onClick={handlePlayPause}
              className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-white transition active:scale-95 disabled:opacity-40"
              style={{ background: "var(--accent)" }}
              aria-label={isPlaying ? "暂停" : "播放"}
            >
              {isPlaying ? (
                <Pause className="h-3.5 w-3.5 fill-current" />
              ) : (
                <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
              )}
            </button>

            <span
              className="tabular-nums w-12 text-right text-[12px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              {formatTimecode(currentTime)}
            </span>

            <input
              type="range"
              min={0}
              max={duration || 1}
              step={0.05}
              value={Math.min(currentTime, duration || 1)}
              onChange={(e) => {
                const next = Number(e.target.value);
                if (videoRef.current) videoRef.current.currentTime = next;
                if (extAudioRef.current && useExternalAudio) {
                  extAudioRef.current.currentTime = next;
                }
                onTimeUpdate(next);
              }}
              className="h-1.5 flex-1 cursor-pointer accent-[var(--accent)]"
            />

            <span
              className="tabular-nums w-12 text-[12px]"
              style={{ color: "var(--text-tertiary)" }}
            >
              {formatTimecode(duration)}
            </span>

            <button
              type="button"
              onClick={() => setShowSubOverlay((v) => !v)}
              title={showSubOverlay ? "隐藏实时字幕预览层" : "开启实时字幕预览层"}
              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full transition"
              style={{
                background: showSubOverlay ? "var(--accent-soft)" : "var(--bg-subtle)",
                color: showSubOverlay ? "var(--accent)" : "var(--text-secondary)",
              }}
            >
              <Captions className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setMuted((m) => !m)}
              title={muted ? "取消静音" : "静音"}
              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full transition"
              style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
            >
              {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
            </button>

            <button
              type="button"
              onClick={() => videoRef.current?.requestFullscreen?.()}
              title="全屏预览"
              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full transition"
              style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Video Source & Audio Stem Switchers */}
          <div
            className="flex flex-col gap-2 pt-2.5"
            style={{ borderTop: "1px solid var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="shrink-0 text-[11.5px] font-medium" style={{ color: "var(--text-tertiary)" }}>
                画面源
              </span>
              <SegmentedControl
                size="sm"
                value={videoTrack}
                onChange={handleSwitchVideoTrack}
                options={[
                  { value: "source", label: "原片", disabled: !tracks.source_video },
                  { value: "clean", label: "去字底片", disabled: !tracks.clean_video },
                  { value: "final", label: "最终成片", disabled: !tracks.final_video },
                ]}
              />
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="shrink-0 text-[11.5px] font-medium" style={{ color: "var(--text-tertiary)" }}>
                音轨监听
              </span>
              <SegmentedControl
                size="sm"
                value={audioTrack}
                onChange={setAudioTrack}
                options={[
                  { value: "embedded", label: "随画面" },
                  { value: "source_audio", label: "原声", disabled: !tracks.source_audio },
                  { value: "vocals", label: "人声", disabled: !tracks.vocals },
                  { value: "bgm", label: "BGM", disabled: !tracks.bgm },
                  { value: "dubbed_audio", label: "配音混音", disabled: !tracks.dubbed_audio },
                ]}
              />
            </div>
          </div>
        </div>
      </div>
    );
  },
);
