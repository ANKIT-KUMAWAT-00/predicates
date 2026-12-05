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

