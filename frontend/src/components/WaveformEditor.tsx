import { useCallback, useEffect, useRef, useState } from "react";
import type { EditRegion } from "../types";

interface WaveformEditorProps {
  audioUrl: string;
  peaks: number[];
  durationSec: number;
  height?: number;
  selectable?: boolean;
  regions?: EditRegion[];
  activeRegionIndex?: number;
  onCreateRegion?: (startSec: number, endSec: number) => void;
  onSelectRegion?: (index: number) => void;
}

export function formatSec(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0.00s";
  if (sec < 60) return `${sec.toFixed(2)}s`;
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function WaveformEditor({
  audioUrl,
  peaks,
  durationSec,
  height = 96,
  selectable = false,
  regions = [],
  activeRegionIndex = 0,
  onCreateRegion,
  onSelectRegion,
}: WaveformEditorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const stopAtRef = useRef<number | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [actualDuration, setActualDuration] = useState(durationSec);
  const [dragRange, setDragRange] = useState<{ start: number; end: number } | null>(null);
  const dragOriginRef = useRef<number | null>(null);

  useEffect(() => {
    setActualDuration(durationSec);
    setCurrentTime(0);
    setIsPlaying(false);
    stopAtRef.current = null;
  }, [audioUrl, durationSec]);

  const effectiveDuration = actualDuration > 0 ? actualDuration : Math.max(durationSec, 0.01);

  const stopPlaybackLoop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const tick = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const now = audio.currentTime;
    setCurrentTime(now);
    if (stopAtRef.current !== null && now >= stopAtRef.current) {
      audio.pause();
      stopAtRef.current = null;
      setIsPlaying(false);
      stopPlaybackLoop();
      return;
    }
    if (!audio.paused && !audio.ended) {
      rafRef.current = requestAnimationFrame(tick);
    } else {
      setIsPlaying(false);
      stopPlaybackLoop();
    }
  }, [stopPlaybackLoop]);

  useEffect(() => stopPlaybackLoop, [stopPlaybackLoop]);

  const playSegment = useCallback(
    (startSec: number, endSec: number | null = null) => {
      const audio = audioRef.current;
      if (!audio) return;
      const clampedStart = Math.max(0, Math.min(startSec, effectiveDuration));
      audio.currentTime = clampedStart;
      setCurrentTime(clampedStart);
      stopAtRef.current = endSec !== null ? Math.min(endSec, effectiveDuration) : null;
      void audio.play().then(() => {
        setIsPlaying(true);
        stopPlaybackLoop();
        rafRef.current = requestAnimationFrame(tick);
      });
    },
    [effectiveDuration, stopPlaybackLoop, tick],
  );

  const togglePlay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (!audio.paused) {
      audio.pause();
      stopAtRef.current = null;
      setIsPlaying(false);
      stopPlaybackLoop();
      return;
    }
    const start = audio.currentTime >= effectiveDuration - 0.04 ? 0 : audio.currentTime;
    playSegment(start, null);
  }, [effectiveDuration, playSegment, stopPlaybackLoop]);

  // Draw waveform onto HiDPI canvas whenever peaks, regions, drag, or playhead changes.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const styles = getComputedStyle(document.documentElement);
    const barColor = styles.getPropertyValue("--wave-bar").trim() || "#9ea3b0";
    const playedColor = styles.getPropertyValue("--wave-played").trim() || "#0050c8";
    const playheadColor = styles.getPropertyValue("--wave-playhead").trim() || "#141416";
    const regionFill = styles.getPropertyValue("--region-fill").trim() || "rgba(180,83,9,0.22)";
    const regionBorder = styles.getPropertyValue("--region-border").trim() || "#b45309";
    const mutedText = styles.getPropertyValue("--text-muted").trim() || "#585862";

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(200, Math.floor(rect.width));
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, width, height);

    const rulerHeight = selectable ? 18 : 0;
    const waveTop = rulerHeight + 4;
    const waveHeight = Math.max(20, height - waveTop - 4);
    const midY = waveTop + waveHeight / 2;

    // Time ruler ticks in interactive mode
    if (selectable && effectiveDuration > 0) {
      const step = effectiveDuration <= 4 ? 0.5 : effectiveDuration <= 15 ? 1 : 2;
      ctx.font = '10px ui-monospace, "SF Mono", Menlo, monospace';
      ctx.fillStyle = mutedText;
      for (let t = 0; t <= effectiveDuration; t += step) {
        const x = (t / effectiveDuration) * width;
        ctx.fillRect(x, 0, 1, 5);
        if (x < width - 26) {
          ctx.fillText(`${t.toFixed(step < 1 ? 1 : 0)}s`, x + 3, 13);
        }
      }
    }

    // Center guide
    ctx.fillStyle = "rgba(128,128,140,0.18)";
    ctx.fillRect(0, midY, width, 1);

    // Waveform bars
    const count = peaks.length;
    if (count > 0) {
      const barSpan = width / count;
      const barWidth = Math.max(1.5, barSpan * 0.68);
      const progressRatio = Math.max(0, Math.min(1, currentTime / effectiveDuration));
      for (let i = 0; i < count; i += 1) {
        const amp = Math.max(0.04, Math.min(1, peaks[i]));
        const barH = Math.max(3, amp * (waveHeight - 6));
        const x = i * barSpan;
        ctx.fillStyle = i / count <= progressRatio ? playedColor : barColor;
        ctx.fillRect(x, midY - barH / 2, barWidth, barH);
      }
    }

    // Draw saved edit regions
    regions.forEach((reg, idx) => {
      const x1 = (reg.start_sec / effectiveDuration) * width;
      const x2 = (reg.end_sec / effectiveDuration) * width;
      const rw = Math.max(3, x2 - x1);
      ctx.fillStyle = regionFill;
      ctx.fillRect(x1, waveTop, rw, waveHeight);

      ctx.strokeStyle = regionBorder;
      ctx.lineWidth = idx === activeRegionIndex ? 2 : 1;
      ctx.strokeRect(x1 + 0.5, waveTop + 0.5, Math.max(1, rw - 1), waveHeight - 1);

      ctx.fillStyle = regionBorder;
      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillText(`#${idx + 1}`, x1 + 4, waveTop + 12);
    });

    // Draw active drag preview
    if (dragRange) {
      const s = Math.min(dragRange.start, dragRange.end);
      const e = Math.max(dragRange.start, dragRange.end);
      const x1 = (s / effectiveDuration) * width;
      const x2 = (e / effectiveDuration) * width;
      ctx.fillStyle = regionFill;
      ctx.fillRect(x1, waveTop, Math.max(2, x2 - x1), waveHeight);
      ctx.strokeStyle = regionBorder;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x1, waveTop, Math.max(2, x2 - x1), waveHeight);
      ctx.setLineDash([]);
    }

    // Playhead
    const playX = Math.max(0, Math.min(width - 1, (currentTime / effectiveDuration) * width));
    ctx.fillStyle = playheadColor;
    ctx.fillRect(playX, waveTop, 2, waveHeight);
  }, [peaks, regions, activeRegionIndex, dragRange, currentTime, effectiveDuration, height, selectable]);

  const timeFromPointer = (clientX: number): number => {
    const canvas = canvasRef.current;
    if (!canvas) return 0;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return Number((ratio * effectiveDuration).toFixed(3));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const sec = timeFromPointer(e.clientX);
    if (!selectable) {
      if (audioRef.current) {
        audioRef.current.currentTime = sec;
        setCurrentTime(sec);
      }
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    dragOriginRef.current = sec;
    setDragRange({ start: sec, end: sec });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!selectable || dragOriginRef.current === null) return;
    const sec = timeFromPointer(e.clientX);
    setDragRange({ start: dragOriginRef.current, end: sec });
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!selectable || dragOriginRef.current === null) return;
    const endSec = timeFromPointer(e.clientX);
    const startSec = dragOriginRef.current;
    dragOriginRef.current = null;
    setDragRange(null);

    const low = Math.min(startSec, endSec);
    const high = Math.max(startSec, endSec);
    if (high - low >= 0.06 && onCreateRegion) {
      onCreateRegion(Number(low.toFixed(3)), Number(high.toFixed(3)));
      return;
    }

    // Click without drag: select clicked region if inside one, otherwise scrub playhead
    const hitIdx = regions.findIndex((r) => endSec >= r.start_sec && endSec <= r.end_sec);
    if (hitIdx >= 0 && onSelectRegion) {
      onSelectRegion(hitIdx);
    }
    if (audioRef.current) {
      audioRef.current.currentTime = endSec;
      setCurrentTime(endSec);
    }
  };

  const activeRegion = regions[activeRegionIndex] ?? null;

  return (
    <div className="waveform-wrap">
      <audio
        ref={audioRef}
        src={audioUrl}
        preload="metadata"
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setActualDuration(d);
        }}
        onEnded={() => {
          setIsPlaying(false);
          stopAtRef.current = null;
          stopPlaybackLoop();
        }}
      />

      <div className="waveform-canvas-box">
        <canvas
          ref={canvasRef}
          className={`waveform-canvas${selectable ? " selectable" : ""}`}
          style={{ height: `${height}px` }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          aria-label={selectable ? "Interactive audio waveform: drag to highlight a word span" : "Audio waveform player"}
        />
      </div>

      <div className="row-between">
        <div className="row">
          <button type="button" className="btn btn-sm btn-primary" onClick={togglePlay}>
            {isPlaying ? "Pause" : "Play"}
          </button>

          {selectable && activeRegion && (
            <>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => playSegment(activeRegion.start_sec, activeRegion.end_sec)}
              >
                Play Selection
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  playSegment(
                    Math.max(0, activeRegion.start_sec - 0.5),
                    Math.min(effectiveDuration, activeRegion.end_sec + 0.5),
                  )
                }
              >
                Play Context (±0.5s)
              </button>
            </>
          )}
        </div>

        <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
          {formatSec(currentTime)} / {formatSec(effectiveDuration)}
        </span>
      </div>
    </div>
  );
}
