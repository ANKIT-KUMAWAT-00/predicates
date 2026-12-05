import React, { useState } from "react";
import { Activity, AlertTriangle, Radio, RefreshCw, WifiOff } from "lucide-react";
import type {
  ConnectionState,
  ProviderRuntimeStatus,
  QuoteTick,
  Timeframe,
} from "../types/market";

interface TopBarProps {
  status: ProviderRuntimeStatus | null;
  quote: QuoteTick | null;
  timeframe: Timeframe;
  onTimeframeChange: (tf: Timeframe) => void;
  onSwitchProvider: (providerId: string, symbol?: string) => Promise<void>;
  onRefresh: () => void;
  wsConnected: boolean;
}

const TIMEFRAMES: Timeframe[] = ["1m", "5m", "15m", "30m", "1h"];

function StatusBadge({ state }: { state: ConnectionState }) {
  if (state === "LIVE") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-xs font-semibold text-emerald-300">
        <Radio className="h-3.5 w-3.5" aria-hidden="true" />
        LIVE
      </span>
    );
  }
  if (state === "DELAYED") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-xs font-semibold text-amber-300">
        <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
        DELAYED
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-xs font-semibold text-rose-300">
      <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
      DISCONNECTED
    </span>
  );
}

function formatIST(iso?: string | null): string {
  if (!iso) return "—";
  try {
    return new Intl.DateTimeFormat("en-IN", {
      timeZone: "Asia/Kolkata",
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    }).format(new Date(iso)) + " IST";
  } catch {
    return iso;
  }
}

export const TopBar: React.FC<TopBarProps> = ({
  status,
  quote,
  timeframe,
  onTimeframeChange,
  onSwitchProvider,
  onRefresh,
  wsConnected,
}) => {
  const [customSymbol, setCustomSymbol] = useState("");
  const [switching, setSwitching] = useState(false);

  const activeProvider = status?.active_provider ?? "—";
  const spotRef = status?.spot_reference_quote ?? null;
  const connState: ConnectionState = status?.connection_state ?? "DISCONNECTED";

  const handleProviderSelect = async (e: React.ChangeEvent<HTMLSelectElement>) => {
    const pid = e.target.value;
    setSwitching(true);
    try {
      await onSwitchProvider(pid, customSymbol.trim() || undefined);
    } finally {
      setSwitching(false);
    }
  };

  const handleApplySymbol = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!status?.active_provider || !customSymbol.trim()) return;
    setSwitching(true);
    try {
      await onSwitchProvider(status.active_provider, customSymbol.trim());
    } finally {
      setSwitching(false);
    }
  };

  return (
    <header className="border-b border-[#1e2636] bg-[#111622] px-3 py-2">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Left: Symbol, Live Price, Bid/Ask/Spread */}
        <div className="flex flex-wrap items-center gap-4 min-w-0">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-amber-400" aria-hidden="true" />
            <span className="text-sm font-bold tracking-wide text-slate-100">
              {status?.symbol || "XAUUSD"}
            </span>
            <StatusBadge state={connState} />
            <span
              className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                wsConnected
                  ? "bg-sky-500/15 text-sky-300 border border-sky-500/30"
                  : "bg-slate-700/40 text-slate-400 border border-slate-600/40"
              }`}
            >
              WS {wsConnected ? "ON" : "OFF"}
            </span>
          </div>

          {/* Active Feed Quote */}
          <div className="flex items-center gap-3 text-xs tabular-nums">
            <div>
              <span className="text-slate-400 mr-1">MID</span>
              <span className="text-base font-bold text-amber-300">
                {quote ? quote.mid.toFixed(2) : "—"}
              </span>
            </div>
            <div>
              <span className="text-slate-400 mr-1">BID</span>
              <span className="font-semibold text-emerald-400">
                {quote ? quote.bid.toFixed(2) : "—"}
              </span>
            </div>
            <div>
              <span className="text-slate-400 mr-1">ASK</span>
              <span className="font-semibold text-rose-400">
                {quote ? quote.ask.toFixed(2) : "—"}
              </span>
            </div>
            <div>
              <span className="text-slate-400 mr-1">SPREAD</span>
              <span className="font-semibold text-slate-200">
                {quote ? `${quote.spread.toFixed(2)} (${quote.spread_bps.toFixed(1)} bps)` : "—"}
              </span>
            </div>
          </div>

          {/* Spot XAU/USD Reference when viewing proxy */}
          {!status?.is_spot_xauusd && spotRef && (
            <div className="hidden xl:flex items-center gap-2 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[11px] tabular-nums">
              <span className="font-semibold text-amber-300">Ref Spot XAU/USD:</span>
              <span className="text-emerald-300">{spotRef.bid.toFixed(2)}</span>
              <span className="text-slate-400">/</span>
              <span className="text-rose-300">{spotRef.ask.toFixed(2)}</span>
              {quote && (
                <span className="text-slate-400">
                  ({spotRef.mid - quote.mid >= 0 ? "+" : ""}
                  {(spotRef.mid - quote.mid).toFixed(2)} vs chart)
                </span>
              )}
            </div>
          )}
        </div>

        {/* Center: Timeframes */}
        <div className="flex items-center gap-1" role="group" aria-label="Chart timeframe">
          {TIMEFRAMES.map((tf) => (
            <button
              key={tf}
              type="button"
              onClick={() => onTimeframeChange(tf)}
              className={`rounded px-2.5 py-1 text-xs font-semibold transition-colors ${
                timeframe === tf
                  ? "bg-amber-500 text-slate-950"
                  : "bg-[#171d2c] text-slate-300 hover:bg-[#1e2638]"
              }`}
            >
              {tf.toUpperCase()}
            </button>
          ))}
        </div>

        {/* Right: Provider Selector, Symbol Override, Last Update */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="sr-only" htmlFor="provider-select">
            Market Data Provider
          </label>
          <select
            id="provider-select"
            value={activeProvider}
            disabled={switching}
            onChange={handleProviderSelect}
            className="rounded border border-[#2a344a] bg-[#0e131e] px-2 py-1 text-xs text-slate-200"
          >
            {(status?.available_providers || []).map((p) => (
              <option key={p.id} value={p.id} disabled={!p.is_available}>
                {p.name} {!p.is_available ? "(Unavailable)" : ""}
              </option>
            ))}
          </select>

          <form onSubmit={handleApplySymbol} className="flex items-center gap-1">
            <input
              type="text"
              value={customSymbol}
              onChange={(e) => setCustomSymbol(e.target.value)}
              placeholder={status?.symbol || "XAUUSD / GOLD"}
              aria-label="Broker symbol override"
              className="w-28 rounded border border-[#2a344a] bg-[#0e131e] px-2 py-1 text-xs text-slate-200 placeholder:text-slate-500"
            />
            <button
              type="submit"
              disabled={switching || !customSymbol.trim()}
              className="rounded border border-[#2a344a] bg-[#171d2c] px-2 py-1 text-xs text-slate-200 hover:bg-[#222b40] disabled:opacity-40"
            >
              Set
            </button>
          </form>

          <button
            type="button"
            onClick={onRefresh}
            title="Reload historical candles and analysis"
            className="inline-flex items-center gap-1 rounded border border-[#2a344a] bg-[#171d2c] px-2 py-1 text-xs text-slate-200 hover:bg-[#222b40]"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Sync
          </button>

          <div className="text-[11px] text-slate-400 tabular-nums">
            <span>Updated: </span>
            <span className="text-slate-200">{formatIST(status?.last_update_iso)}</span>
          </div>
        </div>
      </div>

      {/* Explicit provider limitations / proxy disclosure bar */}
      {status?.limitations && (
        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 border-t border-[#1a2232] pt-1 text-[11px] text-slate-400">
          <span>
            <strong className="text-slate-300">Feed:</strong> {status.active_provider_name} —{" "}
            {status.limitations}
          </span>
          {status.error_message && (
            <span className="text-rose-400">Error: {status.error_message}</span>
          )}
        </div>
      )}
    </header>
  );
};
