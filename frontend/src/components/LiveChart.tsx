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

