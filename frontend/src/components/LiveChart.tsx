import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type CandlestickData,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import type {
  Candle,
  ChartMarker,
  ChartOverlays,
  DataQualityReport,
  KeyLevelLine,
  SRZone,
} from "../types/market";

interface LiveChartProps {
  candles: Candle[];
  overlays: ChartOverlays | null;
  zones?: SRZone[];
  keyLevels?: KeyLevelLine[];
  markers?: ChartMarker[];
  quality?: DataQualityReport | null;
  symbol: string;
  timeframe: string;
}

interface CrosshairReadout {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  tickCount: number;
}

export const LiveChart: React.FC<LiveChartProps> = ({
  candles,
  overlays,
  zones = [],
  keyLevels = [],
  markers = [],
  quality,
  symbol,
  timeframe,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const ema20Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ema50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ema200Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const vwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const bbUpperRef = useRef<ISeriesApi<"Line"> | null>(null);
  const bbLowerRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);

  const [enabledOverlays, setEnabledOverlays] = useState({
    ema20: true,
    ema50: true,
    ema200: false,
    vwap: true,
    bb: false,
    srZones: true,
  });

  const [hovered, setHovered] = useState<CrosshairReadout | null>(null);

  const candleMap = useMemo(() => {
    const map = new Map<number, Candle>();
    for (const c of candles) map.set(c.time, c);
    return map;
  }, [candles]);

  const candleMapRef = useRef(candleMap);
  candleMapRef.current = candleMap;

  const prevSeriesKeyRef = useRef<string>("");
  const prevFirstTimeRef = useRef<number | null>(null);
  const lastPushedTimeRef = useRef<number | null>(null);
  const prevLengthRef = useRef<number>(0);

  // Initialize TradingView Lightweight Charts instance once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    prevSeriesKeyRef.current = "";
    prevFirstTimeRef.current = null;
    lastPushedTimeRef.current = null;
    prevLengthRef.current = 0;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0b0e14" },
        textColor: "#94a3b8",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "#151c29" },
        horzLines: { color: "#151c29" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#475569", labelBackgroundColor: "#1e293b" },
        horzLine: { color: "#475569", labelBackgroundColor: "#1e293b" },
      },
      rightPriceScale: {
        borderColor: "#1e2636",
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: "#1e2636",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 8,
        barSpacing: 8,
      },
      handleScroll: true,
      handleScale: true,
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
      priceFormat: { type: "price", precision: 2, minMove: 0.01 },
    });

    const volumeSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
    });

    const ema20 = chart.addLineSeries({
      color: "#38bdf8",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    const ema50 = chart.addLineSeries({
      color: "#f59e0b",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    const ema200 = chart.addLineSeries({
      color: "#a855f7",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    const vwap = chart.addLineSeries({
      color: "#ec4899",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    const bbUpper = chart.addLineSeries({
      color: "rgba(148, 163, 184, 0.45)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: false,
    });
    const bbLower = chart.addLineSeries({
      color: "rgba(148, 163, 184, 0.45)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHovered(null);
        return;
      }
      const ts = Number(param.time);
      const found = candleMapRef.current.get(ts);
      if (found) {
        setHovered({
          time: found.time,
          open: found.open,
          high: found.high,
          low: found.low,
          close: found.close,
          volume: found.volume,
          tickCount: found.tick_count,
        });
      }
    });

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width, height });
        }
      }
    });
    ro.observe(el);

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volumeSeriesRef.current = volumeSeries;
    ema20Ref.current = ema20;
    ema50Ref.current = ema50;
    ema200Ref.current = ema200;
    vwapRef.current = vwap;
    bbUpperRef.current = bbUpper;
    bbLowerRef.current = bbLower;

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      volumeSeriesRef.current = null;
      prevSeriesKeyRef.current = "";
      prevFirstTimeRef.current = null;
      lastPushedTimeRef.current = null;
      prevLengthRef.current = 0;
    };
  }, []);

  useEffect(() => {
    const cs = candleSeriesRef.current;
    const vs = volumeSeriesRef.current;
    if (!cs || !vs) return;

    if (candles.length === 0) {
      cs.setData([]);
      vs.setData([]);
      lastPushedTimeRef.current = null;
      prevLengthRef.current = 0;
      return;
    }

    const seriesKey = `${symbol}:${timeframe}`;
    const firstTime = candles[0].time;
    const lastBar = candles[candles.length - 1];
    const lastPushed = lastPushedTimeRef.current;

    const fullReload =
      prevSeriesKeyRef.current !== seriesKey ||
      prevFirstTimeRef.current !== firstTime ||
      lastPushed === null ||
      lastBar.time < lastPushed ||
      Math.abs(candles.length - prevLengthRef.current) > 1;

    if (fullReload) {
      const cData: CandlestickData<Time>[] = candles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }));
      const vData = candles.map((c) => ({
        time: c.time as UTCTimestamp,
        value: c.volume,
        color: c.close >= c.open ? "rgba(16, 185, 129, 0.35)" : "rgba(239, 68, 68, 0.35)",
      }));
      cs.setData(cData);
      vs.setData(vData);
      if (prevSeriesKeyRef.current !== seriesKey) {
        chartRef.current?.timeScale().fitContent();
      }
      prevSeriesKeyRef.current = seriesKey;
      prevFirstTimeRef.current = firstTime;
      lastPushedTimeRef.current = lastBar.time;
      prevLengthRef.current = candles.length;
    } else {
      // Only update bars >= lastPushedTime (handles active bar tick & 1-bar rollover safely)
      const tailStart = Math.max(0, candles.length - 2);
      for (let i = tailStart; i < candles.length; i++) {
        const c = candles[i];
        if (c.time < (lastPushedTimeRef.current ?? -Infinity)) {
          continue;
        }
        cs.update({
          time: c.time as UTCTimestamp,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
        });
        vs.update({
          time: c.time as UTCTimestamp,
          value: c.volume,
          color: c.close >= c.open ? "rgba(16, 185, 129, 0.35)" : "rgba(239, 68, 68, 0.35)",
        });
        lastPushedTimeRef.current = c.time;
      }
      prevLengthRef.current = candles.length;
    }
  }, [candles, symbol, timeframe]);

  // Indicator overlays
  useEffect(() => {
    const mapPts = (pts?: { time: number; value: number }[]) =>
      (pts || []).map((p) => ({ time: p.time as UTCTimestamp, value: p.value }));

    ema20Ref.current?.setData(enabledOverlays.ema20 ? mapPts(overlays?.ema20) : []);
    ema50Ref.current?.setData(enabledOverlays.ema50 ? mapPts(overlays?.ema50) : []);
    ema200Ref.current?.setData(enabledOverlays.ema200 ? mapPts(overlays?.ema200) : []);
    vwapRef.current?.setData(enabledOverlays.vwap ? mapPts(overlays?.vwap) : []);
    bbUpperRef.current?.setData(enabledOverlays.bb ? mapPts(overlays?.bb_upper) : []);
    bbLowerRef.current?.setData(enabledOverlays.bb ? mapPts(overlays?.bb_lower) : []);
  }, [overlays, enabledOverlays]);

  // Support/Resistance zones & Key Levels (PDH/PDL/Session)
  useEffect(() => {
    const cs = candleSeriesRef.current;
    if (!cs) return;

    for (const line of priceLinesRef.current) {
      try {
        cs.removePriceLine(line);
      } catch {
        // ignore stale handle
      }
    }
    priceLinesRef.current = [];

    if (!enabledOverlays.srZones) return;

    for (const z of zones.slice(0, 6)) {
      const isSup = z.zone_type === "support";
      const isRes = z.zone_type === "resistance";
      const color = isSup ? "#10b981" : isRes ? "#ef4444" : "#f59e0b";
      const prefix = isSup ? "SUP" : isRes ? "RES" : "PIV";
      const line = cs.createPriceLine({
        price: z.center,
        color,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `${prefix} (${z.touches}t · ${z.score.toFixed(0)})`,
      });
      priceLinesRef.current.push(line);
    }

    for (const lvl of keyLevels) {
      const style =
        lvl.lineStyle === "solid"
          ? LineStyle.Solid
          : lvl.lineStyle === "dotted"
          ? LineStyle.Dotted
          : LineStyle.Dashed;
      const line = cs.createPriceLine({
        price: lvl.price,
        color: lvl.color,
        lineWidth: 1,
        lineStyle: style,
        axisLabelVisible: true,
        title: lvl.label,
      });
      priceLinesRef.current.push(line);
    }
  }, [zones, keyLevels, enabledOverlays.srZones]);

  // Breakout / Retest / BUY / SELL markers
  useEffect(() => {
    const cs = candleSeriesRef.current;
    if (!cs) return;
    const sorted: SeriesMarker<Time>[] = [...markers]
      .sort((a, b) => a.time - b.time)
      .map((m) => ({
        time: m.time as UTCTimestamp,
        position: m.position,
        color: m.color,
        shape: m.shape,
        text: m.text,
      }));
    cs.setMarkers(sorted);
  }, [markers]);

  const activeBar = hovered ?? (candles.length > 0 ? {
    time: candles[candles.length - 1].time,
    open: candles[candles.length - 1].open,
    high: candles[candles.length - 1].high,
    low: candles[candles.length - 1].low,
    close: candles[candles.length - 1].close,
    volume: candles[candles.length - 1].volume,
    tickCount: candles[candles.length - 1].tick_count,
  } : null);

  const toggle = (key: keyof typeof enabledOverlays) =>
    setEnabledOverlays((prev) => ({ ...prev, [key]: !prev[key] }));

  return (
    <section
      aria-label="Live XAUUSD Candlestick Chart"
      className="flex flex-col rounded-lg border border-[#1e2636] bg-[#0b0e14] min-w-0 h-full"
    >
      {/* Chart Toolbar & OHLCV Crosshair Readout */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1e2636] bg-[#111622] px-3 py-1.5 text-xs">
        <div className="flex flex-wrap items-center gap-3 tabular-nums">
          <span className="font-semibold text-slate-200">
            {symbol} · {timeframe.toUpperCase()}
          </span>
          {activeBar ? (
            <>
              <span>
                <span className="text-slate-500">O </span>
                <span className="text-slate-200">{activeBar.open.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-slate-500">H </span>
                <span className="text-emerald-400">{activeBar.high.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-slate-500">L </span>
                <span className="text-rose-400">{activeBar.low.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-slate-500">C </span>
                <span
                  className={
                    activeBar.close >= activeBar.open ? "text-emerald-400" : "text-rose-400"
                  }
                >
                  {activeBar.close.toFixed(2)}
                </span>
              </span>
              <span>
                <span className="text-slate-500">Vol </span>
                <span className="text-sky-300">{activeBar.volume.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-slate-500">Ticks </span>
                <span className="text-slate-300">{activeBar.tickCount}</span>
              </span>
            </>
          ) : (
            <span className="text-slate-400">Waiting for candles...</span>
          )}
        </div>

        {/* Indicator Toggles */}
        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { k: "ema20" as const, label: "EMA20", color: "text-sky-300 border-sky-500/40" },
            { k: "ema50" as const, label: "EMA50", color: "text-amber-300 border-amber-500/40" },
            { k: "ema200" as const, label: "EMA200", color: "text-purple-300 border-purple-500/40" },
            { k: "vwap" as const, label: "VWAP", color: "text-pink-300 border-pink-500/40" },
            { k: "bb" as const, label: "BB(20,2)", color: "text-slate-300 border-slate-500/40" },
            { k: "srZones" as const, label: "S/R Levels", color: "text-emerald-300 border-emerald-500/40" },
          ].map(({ k, label, color }) => (
            <button
              key={k}
              type="button"
              onClick={() => toggle(k)}
              aria-pressed={enabledOverlays[k]}
              className={`rounded border px-2 py-0.5 text-[11px] font-medium transition ${
                enabledOverlays[k]
                  ? `${color} bg-white/5`
                  : "border-[#252f42] text-slate-500 hover:text-slate-300"
              }`}
            >
              {label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => chartRef.current?.timeScale().fitContent()}
            className="rounded border border-[#252f42] bg-[#171d2c] px-2 py-0.5 text-[11px] text-slate-300 hover:bg-[#1f283d]"
          >
            Fit
          </button>
        </div>
      </div>

      {/* Lightweight Charts Canvas */}
      <div className="relative flex-1 min-h-[420px]">
        <div ref={containerRef} className="absolute inset-0" />
        {candles.length === 0 && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none text-xs text-slate-400">
            No historical bars yet for this feed — live candles will appear as ticks arrive.
          </div>
        )}
      </div>

      {/* Footer Quality Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#1e2636] bg-[#111622] px-3 py-1 text-[11px] text-slate-400 tabular-nums">
        <div className="flex items-center gap-3">
          <span>Bars: {candles.length}</span>
          <span>Missing Gaps: {quality?.missing_intervals ?? 0}</span>
          <span>Deduped: {quality?.duplicates_removed ?? 0}</span>
        </div>
        <div className="flex items-center gap-3">
          <span>RSI(14): {overlays?.latest?.rsi14?.toFixed(1) ?? "—"}</span>
          <span>ATR(14): {overlays?.latest?.atr14?.toFixed(2) ?? "—"}</span>
          <span>MACD Hist: {overlays?.latest?.macd_hist?.toFixed(3) ?? "—"}</span>
        </div>
      </div>
    </section>
  );
};
