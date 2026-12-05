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

