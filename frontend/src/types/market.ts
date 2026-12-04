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

export interface KeyLevelLine {
  label: string;
  price: number;
  color: string;
  lineStyle?: "solid" | "dashed" | "dotted";
}

export interface AnalysisResponse {
  timeframe: string;
  generated_at_utc: string;
  market_structure: {
    timeframe: string;
    trend_structure: "BULLISH" | "BEARISH" | "RANGING";
    sequence: string[];
    liquidity_sweeps: Array<{
      time: number;
      side: string;
      swept_level: number;
      wick_extreme: number;
      close_price: number;
      note: string;
    }>;
    supply_demand_zones: Array<{
      id: string;
      zone_type: string;
      low: number;
      high: number;
      impulse_atr: number;
      mitigated: boolean;
    }>;
    session_levels: {
      prev_day_high?: number | null;
      prev_day_low?: number | null;
      prev_asian_high?: number | null;
      prev_asian_low?: number | null;
      prev_london_high?: number | null;
      prev_london_low?: number | null;
      prev_ny_high?: number | null;
      prev_ny_low?: number | null;
    };
    summary: string;
  };
  support_resistance: {
    method: string;
    current_price: number;
    atr14: number;
    zones: SRZone[];
    nearest_support?: SRZone | null;
    nearest_resistance?: SRZone | null;
  };
  breakout: {
    active_status: string;
    summary: string;
    latest_breakout?: {
      direction: string;
      status: string;
      level_price: number;
      atr_distance: number;
      body_to_wick_ratio: number;
      cusum_shift: boolean;
      iforest_anomaly: boolean;
      reasons: string[];
    } | null;
  };
  retest: {
    direction: string;
    status: string;
    breakout_level?: number | null;
    candles_since_breakout: number;
    distance_from_zone_atr?: number | null;
    rejection_wick_ratio?: number | null;
    volatility_state: string;
    reasons: string[];
  };
  fakeout: {
    risk_level: "LOW" | "MODERATE" | "HIGH" | "EXTREME";
    trap_detected: string;
    liquidity_sweeps_count: number;
    sweep_guidance: string;
    reasons: string[];
  };
  manipulation?: {
    in_manipulation_zone: boolean;
    zone_low?: number | null;
    zone_high?: number | null;
    efficiency_ratio: number;
    wick_dominance: number;
    manipulation_score: number;
    escape_condition: string;
    reasons: string[];
  };
  learner?: {
    total_lessons: number;
    db_live_lessons: number;
    db_live_win_rate?: number | null;
    learned_win_rate?: number | null;
    learned_tp_atr: number;
    learned_sl_atr: number;
    mistake_veto_buy: boolean;
    mistake_veto_sell: boolean;
    buy_veto_reason: string;
    sell_veto_reason: string;
    recent_lessons: Array<{
      side: string;
      outcome: string;
      mfe_atr: number;
      mae_atr: number;
      source: string;
      note: string;
    }>;
    summary: string;
  };
  regime: {
    regime: string;
    hmm_state: number;
    hmm_state_probabilities: number[];
    hmm_entropy: number;
    kmeans_cluster: number;
    kmeans_label: string;
    pca_explained_variance: number[];
    changepoints: Array<{ time: number; method: string; note: string }>;
    bars_since_last_changepoint?: number | null;
    volatility_percentile: number;
    evidence: string[];
    explanation: string;
    model_health: string;
  };
  ml_forecast?: {
    timeframe: string;
    horizon_bars: number;
    prob_up: number;
    prob_down: number;
    prob_neutral: number;
    ml_bias: "BULLISH" | "BEARISH" | "NEUTRAL";
    gbdt_prob_up: number;
    gbdt_prob_down: number;
    gru_prob_up: number;
    gru_prob_down: number;
    oos_directional_precision?: number | null;
    oos_directional_signals: number;
    edge_verified: boolean;
    model_status: string;
    summary: string;
    top_drivers: string[];
  };
  deep_unsupervised?: {
    timeframe: string;
    latent_dim: number;
    n_clusters: number;
    active_cluster: number;
    cluster_archetype: string;
    cluster_posterior_prob: number;
    vae_recon_mse: number;
    vae_mse_p95: number;
    is_novel_regime_shift: boolean;
    cluster_chop_rate: number;
    cluster_median_mfe_atr: number;
    cluster_oos_hit_rate?: number | null;
    cluster_oos_samples: number;
    cluster_edge_verified: boolean;
    model_status: string;
    clusters: Array<{
      cluster_id: number;
      archetype: string;
      train_count: number;
      mean_fwd_atr: number;
      chop_rate: number;
      oos_samples: number;
      oos_hit_rate?: number | null;
    }>;
    summary: string;
  };
  anomaly: {
    is_anomalous_now: boolean;
    iforest_anomaly_now: boolean;
    autoencoder_anomaly_now: boolean;
    current_iforest_score: number;
    current_ae_mse: number;
    ae_threshold_p95: number;
    recent_anomalies: Array<{ time: number; reason: string }>;
    summary: string;
  };
  mtf: {
    biases: Array<{
      timeframe: string;
      role: string;
      structure: string;
      last_sequence: string[];
    }>;
    alignment_state: string;
    conflict_detected: boolean;
    higher_tf_bias: string;
    lower_tf_bias: string;
    explanation: string;
  };
  fundamentals: {
    dxy: MacroMetric;
    us10y_nominal: MacroMetric;
    us10y_real_yield: MacroMetric;
    macro_bias_for_gold: string;
    high_impact_news_within_60m: boolean;
    upcoming_events: Array<{
      title: string;
      country: string;
      impact: string;
      release_time_ist: string;
      is_upcoming: boolean;
      previous: string;
      forecast: string;
      actual: string;
      expected_gold_impact: string;
      data_status: string;
    }>;
    fed_announcements: Array<{ title: string; published_ist: string; link: string }>;
    news?: {
      sentiment: "BULLISH" | "BEARISH" | "MIXED" | "NEUTRAL";
      sentiment_score: number;
      breaking_news_active: boolean;
      breaking_focus?: NewsArticle | null;
      articles: NewsArticle[];
      summary: string;
      last_refresh_ist: string;
    } | null;
    speeches?: {
      overall_tone: "HAWKISH" | "DOVISH" | "MIXED_VOLATILITY" | "NEUTRAL";
      tone_score: number;
      recent_speech_active: boolean;
      top_speech?: SpeechItem | null;
      speeches: SpeechItem[];
      summary: string;
      last_refresh_ist: string;
    } | null;
    last_refresh_ist: string;
    limitations: string;
  };
  decision: {
    decision: "BUY" | "SELL" | "WAIT" | "NO TRADE";
    current_regime: string;
    market_structure: string;
    support_resistance_summary: string;
    breakout_confirmation: string;
    retest_confirmation: string;
    fakeout_risk: string;
    manipulation_status?: string;
    momentum_status: string;
    mtf_alignment: string;
    news_risk: string;
    breaking_news_focus?: string;
    speech_focus?: string;
    spread_conditions: string;
    ml_forecast_summary?: string;
    deep_latent_summary?: string;
    learning_summary?: string;
    entry_zone_low?: number | null;
    entry_zone_high?: number | null;
    invalidation_level?: number | null;
    stop_loss?: number | null;
    take_profit?: number | null;
    take_profit_1?: number | null;
    risk_reward_ratio?: number | null;
    buy_plan?: {
      side: "BUY" | "SELL";
      status: "ACTIVE" | "STANDBY";
      trigger_condition: string;
      entry_zone_low: number;
      entry_zone_high: number;
      stop_loss: number;
      take_profit: number;
      take_profit_1?: number | null;
      risk_reward_ratio: number;
    } | null;
    sell_plan?: {
      side: "BUY" | "SELL";
      status: "ACTIVE" | "STANDBY";
      trigger_condition: string;
      entry_zone_low: number;
      entry_zone_high: number;
      stop_loss: number;
      take_profit: number;
      take_profit_1?: number | null;
      risk_reward_ratio: number;
    } | null;
    reasons_for: string[];
    reasons_against: string[];
    oos_calibrated_win_rate?: number | null;
    oos_sample_size: number;
    calibration_note: string;
  };
  backtest_summary: {
    total_bars_tested: number;
    walk_forward_folds: number;
    spread_assumed: number;
    overall: BacktestPeriodMetrics;
    normal_periods: BacktestPeriodMetrics;
    high_vol_news_periods: BacktestPeriodMetrics;
  };
  chart_markers: ChartMarker[];
  key_levels: KeyLevelLine[];
}

export interface NewsArticle {
  title: string;
  source: string;
  url: string;
  published_utc: string;
  published_ist: string;
  age_minutes: number;
  is_breaking: boolean;
  extracted_summary: string;
  scraped_full_article: boolean;
  impact: "BULLISH_FOR_GOLD" | "BEARISH_FOR_GOLD" | "MIXED_VOLATILITY" | "NEUTRAL";
  impact_score: number;
  causal_drivers: string[];
  expected_market_effect: string;
}

export interface SpeechItem {
  title: string;
  speaker_or_source: string;
  category: "FED_SPEECH" | "FED_TESTIMONY" | "US_POLICY_REMARKS";
  url: string;
  published_ist: string;
  age_hours: number;
  is_recent: boolean;
  policy_tone: "HAWKISH" | "DOVISH" | "MIXED_VOLATILITY" | "NEUTRAL";
  gold_impact: "BEARISH_FOR_GOLD" | "BULLISH_FOR_GOLD" | "MIXED_VOLATILITY" | "NEUTRAL";
  impact_score: number;
  excerpt: string;
  scraped_transcript: boolean;
  expected_market_effect: string;
}

export interface MacroMetric {
  symbol: string;
  name: string;
  value?: number | null;
  change_pct?: number | null;
  unit: string;
  gold_bias: string;
  status: "VERIFIED" | "UNAVAILABLE";
  last_update_ist?: string | null;
  note: string;
}

export interface BacktestPeriodMetrics {
  label: string;
  total_trades: number;
  win_rate: number;
  profit_factor: number;
  max_drawdown_pct: number;
  expectancy_usd: number;
  avg_trade_duration_bars: number;
  net_pnl_usd: number;
}
