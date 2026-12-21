import { useEffect, useRef, useState } from "react";
import {
  createChart,
  ColorType,
  CrosshairMode,
  IChartApi,
  IPriceLine,
  ISeriesApi,
  LineStyle,
  SeriesMarker,
  Time,
} from "lightweight-charts";

export interface PlanCandle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  phase?: "past" | "decision" | "future";
  ema20?: number | null;
  rsi14?: number | null;
  macd_hist?: number | null;
  atr_pct?: number | null;
  r_latent?: number | null;
  r_step?: number | null;
  plan_status?: string | null;
}

export interface PlanMarker {
  time: number;
  kind: string;
  position: "aboveBar" | "belowBar" | "inBar";
  shape: "circle" | "square" | "arrowUp" | "arrowDown";
  color: string;
  text: string;
  price?: number;
}

export interface PlanPriceLine {
  price: number;
  color: string;
  title: string;
}

export default function PlanChart({
  candles,
  markers = [],
  priceLines = [],
  decisionTime,
  height = 460,
  isFullscreen = false,
  onToggleFullscreen,
}: {
  candles: PlanCandle[];
  markers?: PlanMarker[];
  priceLines?: PlanPriceLine[];
  decisionTime?: number;
  height?: number;
  isFullscreen?: boolean;
  onToggleFullscreen?: () => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const emaRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rLatentHistRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const rLatentLineRef = useRef<ISeriesApi<"Line"> | null>(null);
  const linesRef = useRef<IPriceLine[]>([]);

  const [showEma, setShowEma] = useState(true);
  const [showRLatent, setShowRLatent] = useState(true);
  const [showIntermediate, setShowIntermediate] = useState(true);
  const [hovered, setHovered] = useState<PlanCandle | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const actualHeight = isFullscreen ? window.innerHeight - 80 : height;

    const chart = createChart(containerRef.current, {
      height: actualHeight,
      layout: {
        background: { type: ColorType.Solid, color: "#0B1220" },
        textColor: "#CBD5E1",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(36,51,82,0.4)" },
        horzLines: { color: "rgba(36,51,82,0.4)" },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderColor: "#243352" },
      timeScale: { borderColor: "#243352", timeVisible: true, secondsVisible: false, rightOffset: 6 },
    });

    const series = chart.addCandlestickSeries({
      upColor: "#22C55E",
      downColor: "#EF4444",
      borderUpColor: "#22C55E",
      borderDownColor: "#EF4444",
      wickUpColor: "#22C55E",
      wickDownColor: "#EF4444",
      priceLineVisible: false,
    });

    const vol = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "vol",
    });
    chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.85, bottom: 0 } });

    // EMA 20 overlay
    const ema = chart.addLineSeries({
      color: "#F59E0B",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
      title: "EMA20",
    });

    // Latent Return (R) Delta Histogram & Cumulative Line
    const rHist = chart.addHistogramSeries({
      priceScaleId: "r_scale",
      priceFormat: { type: "custom", formatter: (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}R` },
    });
    chart.priceScale("r_scale").applyOptions({ scaleMargins: { top: 0.70, bottom: 0.02 } });

    const rLine = chart.addLineSeries({
      priceScaleId: "r_scale",
      color: "#38BDF8",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: false,
      title: "R latent cumulé",
    });

    chartRef.current = chart;
    seriesRef.current = series;
    volRef.current = vol;
    emaRef.current = ema;
    rLatentHistRef.current = rHist;
    rLatentLineRef.current = rLine;

    // Crosshair listener for HUD
    chart.subscribeCrosshairMove((param) => {
      if (!param.time || !candles.length) {
        setHovered(null);
        return;
      }
      const t = param.time as number;
      const found = candles.find((c) => c.time === t);
      setHovered(found || null);
    });

    const ro = new ResizeObserver(() => {
      if (containerRef.current) {
        chart.applyOptions({
          width: containerRef.current.clientWidth,
          height: isFullscreen ? window.innerHeight - 80 : height,
        });
      }
    });
    ro.observe(containerRef.current);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
      volRef.current = null;
      emaRef.current = null;
      rLatentHistRef.current = null;
      rLatentLineRef.current = null;
      linesRef.current = [];
    };
  }, [height, isFullscreen]);

  useEffect(() => {
    const chart = chartRef.current;
    const series = seriesRef.current;
    const vol = volRef.current;
    const ema = emaRef.current;
    const rHist = rLatentHistRef.current;
    const rLine = rLatentLineRef.current;
    if (!chart || !series || !vol) return;

    // 1. Candlestick Data
    series.setData(
      candles.map((c) => ({
        time: c.time as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    // 2. Volume Data
    vol.setData(
      candles.map((c) => ({
        time: c.time as Time,
        value: c.volume,
        color:
          c.phase === "future"
            ? c.close >= c.open
              ? "rgba(34,197,94,0.14)"
              : "rgba(239,68,68,0.14)"
            : c.close >= c.open
            ? "rgba(34,197,94,0.35)"
            : "rgba(239,68,68,0.35)",
      }))
    );

    // 3. EMA 20 Overlay (converted to dollars = close / ema_20_ratio)
    if (ema) {
      if (showEma) {
        const emaPoints = candles
          .filter((c) => c.ema20 != null && isFinite(c.ema20))
          .map((c) => ({ time: c.time as Time, value: c.ema20 as number }));
        ema.setData(emaPoints);
      } else {
        ema.setData([]);
      }
    }

    // 4. Latent Return (R) Panes
    if (rHist && rLine) {
      if (showRLatent) {
        const rHistData = candles
          .filter((c) => c.r_step != null)
          .map((c) => ({
            time: c.time as Time,
            value: c.r_step as number,
            color: (c.r_step as number) >= 0 ? "rgba(34,197,94,0.7)" : "rgba(239,68,68,0.7)",
          }));
        rHist.setData(rHistData);

        const rLineData = candles
          .filter((c) => c.r_latent != null)
          .map((c) => ({
            time: c.time as Time,
            value: c.r_latent as number,
          }));
        rLine.setData(rLineData);
      } else {
        rHist.setData([]);
        rLine.setData([]);
      }
    }

    // 5. Price lines (Entry, SL, TP)
    for (const line of linesRef.current) {
      try {
        series.removePriceLine(line);
      } catch {
        /* chart removed */
      }
    }
    linesRef.current = priceLines.map((p) =>
      series.createPriceLine({
        price: p.price,
        color: p.color,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: p.title,
      })
    );

    // 6. Markers (filter PLAN_OPEN if disabled)
    const filteredMarkers = markers.filter((m) => {
      if (m.kind === "PLAN_OPEN" && !showIntermediate) return false;
      return true;
    });

    const all: SeriesMarker<Time>[] = filteredMarkers
      .map((m) => ({
        time: m.time as Time,
        position: m.position,
        shape: m.shape,
        color: m.color,
        text: m.text,
      }))
      .sort((a, b) => (a.time as number) - (b.time as number));

    if (decisionTime) {
      all.push({
        time: decisionTime as Time,
        position: "belowBar",
        shape: "square",
        color: "#64748B",
        text: "DÉCISION",
      });
      all.sort((a, b) => (a.time as number) - (b.time as number));
    }

    const seen = new Set<string>();
    const deduped = all.filter((m) => {
      const k = `${m.time}-${m.shape}-${m.position}-${m.text}`;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
    series.setMarkers(deduped);
    chart.timeScale().fitContent();
  }, [candles, markers, priceLines, decisionTime, showEma, showRLatent, showIntermediate]);

  return (
    <div className={`relative ${isFullscreen ? "fixed inset-0 z-50 bg-[#0B1220] p-4 flex flex-col" : "w-full"}`}>
      {/* Chart Toolbar & Interactive HUD */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 text-xs font-mono border-b border-edge/60 mb-1">
        <div className="flex items-center gap-2">
          {onToggleFullscreen && (
            <button
              onClick={onToggleFullscreen}
              className="px-2.5 py-1 rounded border border-edge bg-panel2 hover:bg-panel text-zinc-200 flex items-center gap-1.5 shadow-sm"
              title={isFullscreen ? "Quitter le plein écran (ESC)" : "Passer en mode plein écran"}
            >
              <span>{isFullscreen ? "✕ Réduire" : "⛶ Plein écran"}</span>
            </button>
          )}

          <button
            onClick={() => setShowEma((v) => !v)}
            className={`px-2 py-0.5 rounded border text-[11px] ${
              showEma ? "border-amber-500/60 bg-amber-500/20 text-amber-300" : "border-edge text-muted opacity-60"
            }`}
          >
            EMA 20 {showEma ? "✓" : "✗"}
          </button>

          <button
            onClick={() => setShowRLatent((v) => !v)}
            className={`px-2 py-0.5 rounded border text-[11px] ${
              showRLatent ? "border-info/60 bg-info/20 text-info" : "border-edge text-muted opacity-60"
            }`}
          >
            Rendement Latent (R) {showRLatent ? "✓" : "✗"}
          </button>

          <button
            onClick={() => setShowIntermediate((v) => !v)}
            className={`px-2 py-0.5 rounded border text-[11px] ${
              showIntermediate ? "border-zinc-500 bg-zinc-800 text-zinc-300" : "border-edge text-muted opacity-60"
            }`}
          >
            Étapes Plan (H+n) {showIntermediate ? "✓" : "✗"}
          </button>
        </div>

        {/* Real-time Candle Inspector HUD */}
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
          {hovered ? (
            <>
              <span className="text-zinc-200">
                {new Date(hovered.time * 1000).toISOString().replace("T", " ").slice(0, 16)}
              </span>
              <span>
                C: <span className="text-zinc-100 font-semibold">${hovered.close.toFixed(2)}</span>
              </span>
              {hovered.ema20 != null && (
                <span>
                  EMA20: <span className="text-amber-400">${hovered.ema20.toFixed(2)}</span>
                </span>
              )}
              {hovered.rsi14 != null && (
                <span>
                  RSI: <span className="text-purple-400">{hovered.rsi14.toFixed(1)}</span>
                </span>
              )}
              {hovered.r_latent != null && (
                <span>
                  R latent:{" "}
                  <span className={hovered.r_latent >= 0 ? "text-up font-semibold" : "text-down font-semibold"}>
                    {hovered.r_latent >= 0 ? "+" : ""}
                    {hovered.r_latent.toFixed(3)}R
                  </span>
                </span>
              )}
              {hovered.plan_status && (
                <span className="px-1.5 py-0.2 rounded bg-panel2 border border-edge text-accent">
                  {hovered.plan_status}
                </span>
              )}
            </>
          ) : (
            <span className="text-muted text-[10px]">Survolez les bougies pour inspecter l'état exact</span>
          )}
        </div>
      </div>

      {/* Main Chart Canvas */}
      <div
        ref={containerRef}
        className="w-full flex-1"
        style={{ height: isFullscreen ? "calc(100vh - 100px)" : height }}
      />
    </div>
  );
}
