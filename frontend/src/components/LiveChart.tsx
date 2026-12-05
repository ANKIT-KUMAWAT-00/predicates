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

