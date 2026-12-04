export type Timeframe = "1m" | "5m" | "15m" | "30m" | "1h";

export type ConnectionState = "LIVE" | "DELAYED" | "DISCONNECTED";

export interface QuoteTick {
  provider: string;
  symbol: string;
  bid: number;
  ask: number;
  mid: number;
  spread: number;
  spread_bps: number;
  timestamp_ms: number;
  timestamp_iso: string;
  volume: number;
  is_live: boolean;
  note?: string | null;
}

export interface Candle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  tick_count: number;
  is_closed: boolean;
  provider: string;
  symbol: string;
  timeframe: Timeframe;
}

export interface DataQualityReport {
  total_candles: number;
  duplicates_removed: number;
  invalid_candles_dropped: number;
  missing_intervals: number;
  missing_timestamps: number[];
  first_timestamp?: number | null;
  last_timestamp?: number | null;
}

export interface ProviderInfo {
  id: string;
  name: string;
  category: string;
  is_available: boolean;
  is_spot_xauusd: boolean;
  supports_historical: boolean;
  supports_live_ticks: boolean;
  default_symbol: string;
  supported_symbols: string[];
  limitations: string;
  unavailable_reason?: string | null;
}

