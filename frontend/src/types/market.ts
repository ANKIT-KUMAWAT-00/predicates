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

export interface ProviderRuntimeStatus {
  active_provider: string;
  active_provider_name: string;
  symbol: string;
  connection_state: ConnectionState;
  last_update_ms?: number | null;
  last_update_iso?: string | null;
  age_seconds?: number | null;
  error_message?: string | null;
  limitations: string;
  is_spot_xauusd: boolean;
  available_providers: ProviderInfo[];
  spot_reference_quote?: QuoteTick | null;
}

export interface IndicatorPoint {
  time: number;
  value: number;
}

export interface ChartOverlays {
  ema20: IndicatorPoint[];
  ema50: IndicatorPoint[];
  ema200: IndicatorPoint[];
  vwap: IndicatorPoint[];
  bb_upper: IndicatorPoint[];
  bb_lower: IndicatorPoint[];
  rsi14: IndicatorPoint[];
  atr14: IndicatorPoint[];
  latest: Record<string, number | null>;
}

export interface SRZone {
  id: string;
  zone_type: "support" | "resistance" | "pivot";
  low: number;
  high: number;
  center: number;
  touches: number;
  rejection_strength: number;
  historical_reaction_atr: number;
  distance_pct: number;
  recency_score: number;
  timeframe: string;
  score: number;
  last_touch_time: number;
  clustering_method: string;
}

export interface ChartMarker {
  time: number;
  position: "aboveBar" | "belowBar" | "inBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle" | "square";
  text: string;
}

