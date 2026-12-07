import React from "react";
import { Calendar, ExternalLink, Globe, Mic, Newspaper } from "lucide-react";
import type { AnalysisResponse } from "../types/market";

interface CalendarPanelProps {
  fundamentals: AnalysisResponse["fundamentals"] | null;
}

export const CalendarPanel: React.FC<CalendarPanelProps> = ({ fundamentals }) => {
  if (!fundamentals) {
    return (
      <section className="rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs text-slate-400">
        Loading macro, live news & economic calendar...
      </section>
    );
  }

  const metrics = [fundamentals.dxy, fundamentals.us10y_nominal, fundamentals.us10y_real_yield];
  const news = fundamentals.news ?? null;
  const speeches = fundamentals.speeches ?? null;

  const impactPill = (imp: string) => {
    if (imp === "BULLISH_FOR_GOLD" || imp === "BULLISH" || imp === "DOVISH") {
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/40";
    }
    if (imp === "BEARISH_FOR_GOLD" || imp === "BEARISH" || imp === "HAWKISH") {
      return "bg-rose-500/15 text-rose-300 border-rose-500/40";
    }
    if (imp === "MIXED_VOLATILITY" || imp === "MIXED") {
      return "bg-amber-500/15 text-amber-300 border-amber-500/40";
    }
    return "bg-slate-700/40 text-slate-300 border-slate-600/40";
  };

  return (
    <section
      aria-label="Fundamental, Breaking News & Economic Calendar Panel"
      className="flex flex-col gap-2.5 rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs"
    >
      <div className="flex items-center justify-between border-b border-[#1e2636] pb-2">
        <h2 className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-300">
          <Globe className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
          Macro, Live News Impact & Calendar (IST)
        </h2>
        <span className="text-[10px] text-slate-400">{fundamentals.last_refresh_ist}</span>
      </div>

      {/* Macro Drivers: DXY, US10Y, Real Yield */}
      <div className="grid grid-cols-3 gap-1.5 tabular-nums">
        {metrics.map((m) => (
          <div
            key={m.symbol}
            title={m.note}
            className="rounded border border-[#1a2232] bg-[#0b0e14] p-2"
          >
            <div className="flex items-center justify-between gap-1">
              <span className="text-[10px] text-slate-400 truncate">{m.name}</span>
              <span
                className={`text-[9px] px-1 rounded ${
                  m.status === "VERIFIED"
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-slate-700/50 text-slate-400"
                }`}
              >
                {m.status}
              </span>
            </div>
            <div className="mt-0.5 text-sm font-bold text-slate-100">
              {m.value !== null && m.value !== undefined ? `${m.value}${m.unit === "%" ? "%" : ""}` : "Unavailable"}
            </div>
            <div className="text-[10px] text-slate-400">
              {m.change_pct !== null && m.change_pct !== undefined
                ? `${m.change_pct >= 0 ? "+" : ""}${m.change_pct.toFixed(2)}%`
                : m.gold_bias}
            </div>
          </div>
        ))}
      </div>

      {/* Live Scraped Gold & Macro News Impact Section */}
      {news && (
        <div className="rounded border border-[#222e44] bg-[#0b0e14] p-2 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-slate-300">
              <Newspaper className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              Live Gold & Macro News Scraper
              {news.breaking_news_active && (
                <span className="rounded bg-rose-500/20 border border-rose-500/40 px-1.5 py-0.2 text-[9px] text-rose-300">
                  BREAKING FOCUS
                </span>
              )}
            </span>
            <span
              className={`rounded border px-2 py-0.5 text-[10px] font-bold tabular-nums ${impactPill(
                news.sentiment
              )}`}
            >
              NEWS BIAS: {news.sentiment} ({news.sentiment_score >= 0 ? "+" : ""}
              {news.sentiment_score.toFixed(2)})
            </span>
          </div>

