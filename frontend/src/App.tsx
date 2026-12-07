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

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "pong") return;
          if (msg.status) setStatus(msg.status);
          if (msg.quote) {
            if (activeProviderRef.current && msg.quote.provider !== activeProviderRef.current) {
              return;
            }
            setQuote(msg.quote);
          }
          if (msg.type === "market_update" && msg.candles) {
            const updated: Candle | undefined = msg.candles[timeframeRef.current];
            if (updated && (!activeProviderRef.current || updated.provider === activeProviderRef.current)) {
              setCandles((prev) => {
                if (prev.length === 0) return [updated];
                const last = prev[prev.length - 1];
                if (last.time === updated.time) {
                  return [...prev.slice(0, -1), updated];
                }
                if (updated.time > last.time) {
                  return [...prev, updated];
                }
                return prev;
              });
            }
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        setWsConnected(false);
        if (pingTimer) window.clearInterval(pingTimer);
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };

      ws.onerror = () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.close();
        }
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      if (pingTimer) window.clearInterval(pingTimer);
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.close();
      }
    };
  }, []);

  const handleSwitchProvider = async (providerId: string, symbol?: string) => {
    const res = await fetch("/api/v1/provider", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider_id: providerId, symbol }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setErrorMsg(err.detail || "Failed to switch provider");
      return;
    }
    const data = await res.json();
    setCandles([]);
    setQuote(null);
    setAnalysis(null);
    if (data.status) setStatus(data.status);
    await loadCandlesAndAnalysis(timeframe, true);
  };

  return (
    <div className="flex min-h-dvh lg:h-dvh flex-col bg-[#0b0e14] text-slate-100">
      <TopBar
        status={status}
        quote={quote}
        timeframe={timeframe}
        onTimeframeChange={setTimeframe}
        onSwitchProvider={handleSwitchProvider}
        onRefresh={() => loadCandlesAndAnalysis(timeframe, true)}
        wsConnected={wsConnected}
      />

      {errorMsg && (
        <div
          role="alert"
          className="border-b border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs text-rose-200"
        >
          {errorMsg}
        </div>
      )}

      <main className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-2 p-2">
        {/* Left: Live Chart + Macro/Calendar */}
        <div className="lg:col-span-8 flex flex-col gap-2 min-h-0">
          <div className="flex-1 min-h-[440px]">
            <LiveChart
              candles={candles}
              overlays={overlays}
              zones={analysis?.support_resistance.zones || []}
              keyLevels={analysis?.key_levels || []}
              markers={analysis?.chart_markers || []}
              quality={quality}
              symbol={status?.symbol || "XAUUSD"}
              timeframe={timeframe}
            />
          </div>
          <CalendarPanel fundamentals={analysis?.fundamentals || null} />
        </div>

        {/* Right: Signals, Intelligence, ML Monitoring */}
        <aside className="lg:col-span-4 flex flex-col gap-2 min-h-0 panel-scroll">
          <SignalPanel decision={analysis?.decision || null} />
          <IntelligencePanel analysis={analysis} />
          <MLMonitorPanel analysis={analysis} />
        </aside>
      </main>
    </div>
  );
}

export default App;
