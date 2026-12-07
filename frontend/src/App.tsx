import { useCallback, useEffect, useRef, useState } from "react";
import { CalendarPanel } from "./components/CalendarPanel";
import { IntelligencePanel } from "./components/IntelligencePanel";
import { LiveChart } from "./components/LiveChart";
import { MLMonitorPanel } from "./components/MLMonitorPanel";
import { SignalPanel } from "./components/SignalPanel";
import { TopBar } from "./components/TopBar";
import type {
  AnalysisResponse,
  Candle,
  ChartOverlays,
  DataQualityReport,
  ProviderRuntimeStatus,
  QuoteTick,
  Timeframe,
} from "./types/market";

export function App() {
  const [timeframe, setTimeframe] = useState<Timeframe>("5m");
  const [candles, setCandles] = useState<Candle[]>([]);
  const [overlays, setOverlays] = useState<ChartOverlays | null>(null);
  const [quality, setQuality] = useState<DataQualityReport | null>(null);
  const [status, setStatus] = useState<ProviderRuntimeStatus | null>(null);
  const [quote, setQuote] = useState<QuoteTick | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const timeframeRef = useRef<Timeframe>(timeframe);
  timeframeRef.current = timeframe;
  const activeProviderRef = useRef<string | null>(null);
  activeProviderRef.current = status?.active_provider ?? null;

  const loadCandlesAndAnalysis = useCallback(async (tf: Timeframe, refresh = false) => {
    try {
      setErrorMsg(null);
      const [candlesRes, analysisRes] = await Promise.all([
        fetch(`/api/v1/candles?timeframe=${encodeURIComponent(tf)}&limit=400&refresh=${refresh}`),
        fetch(`/api/v1/analysis?timeframe=${encodeURIComponent(tf)}&limit=300`),
      ]);

