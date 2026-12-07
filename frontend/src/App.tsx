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

      if (!candlesRes.ok) {
        const err = await candlesRes.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${candlesRes.status}`);
      }
      const cData = await candlesRes.json();
      setCandles(cData.candles || []);
      setQuality(cData.quality || null);
      setOverlays(cData.indicators || null);
      if (cData.status) setStatus(cData.status);

      if (analysisRes.ok) {
        const aData: AnalysisResponse = await analysisRes.json();
        setAnalysis(aData);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load market data");
    }
  }, []);

  useEffect(() => {
    loadCandlesAndAnalysis(timeframe, false);
    const interval = window.setInterval(() => {
      loadCandlesAndAnalysis(timeframeRef.current, false);
    }, 25000);
    return () => window.clearInterval(interval);
  }, [timeframe, loadCandlesAndAnalysis]);

  // Persistent WebSocket for sub-second live quotes and forming candle updates
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let pingTimer: number | null = null;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${window.location.host}/ws/market`);

      ws.onopen = () => {
        if (disposed) {
          ws?.close();
          return;
        }
        setWsConnected(true);
        pingTimer = window.setInterval(() => {
          if (ws?.readyState === WebSocket.OPEN) {
            ws.send("ping");
          }
        }, 15000);
      };

