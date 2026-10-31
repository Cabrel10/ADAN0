import { useEffect, useRef } from "react";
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
}

export interface PlanMarker {
  time: number;
  kind: string;
  position: "aboveBar" | "belowBar" | "inBar";
  shape: "circle" | "square" | "arrowUp" | "arrowDown";
  color: string;
  text: string;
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
}: {
  candles: PlanCandle[];
  markers?: PlanMarker[];
  priceLines?: PlanPriceLine[];
  decisionTime?: number;
  height?: number;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const linesRef = useRef<IPriceLine[]>([]);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      height,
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
      timeScale: { borderColor: "#243352", timeVisible: true, secondsVisible: false, rightOffset: 4 },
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
    chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.84, bottom: 0 } });
    chartRef.current = chart;
    seriesRef.current = series;
    volRef.current = vol;

    const ro = new ResizeObserver(() => {
      if (containerRef.current) chart.applyOptions({ width: containerRef.current.clientWidth });
    });
    ro.observe(containerRef.current);
    chart.applyOptions({ width: containerRef.current.clientWidth });

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
      volRef.current = null;
      linesRef.current = [];
    };
  }, [height]);

  useEffect(() => {
    const chart = chartRef.current;
    const series = seriesRef.current;
    const vol = volRef.current;
    if (!chart || !series || !vol) return;

    series.setData(
      candles.map((c) => ({
        time: c.time as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );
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

    // Remove previous price lines before recreating them.
    for (const line of linesRef.current) {
      try {
        series.removePriceLine(line);
      } catch {
        /* chart already replaced */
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

    const all: SeriesMarker<Time>[] = markers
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
  }, [candles, markers, priceLines, decisionTime]);

  return <div ref={containerRef} className="w-full" style={{ height }} />;
}
