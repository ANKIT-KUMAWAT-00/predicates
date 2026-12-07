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

          {news.breaking_focus && (
            <div className="rounded border border-[#2a3852] bg-[#111622] p-2 text-[11px]">
              <div className="flex items-start justify-between gap-2">
                <a
                  href={news.breaking_focus.url}
                  target="_blank"
                  rel="noreferrer"
                  className="font-semibold text-slate-100 hover:text-amber-300 inline-flex items-center gap-1"
                >
                  <span>{news.breaking_focus.title}</span>
                  <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
                </a>
                <span
                  className={`shrink-0 rounded border px-1.5 py-0.5 text-[9px] font-bold ${impactPill(
                    news.breaking_focus.impact
                  )}`}
                >
                  {news.breaking_focus.impact.replace("_FOR_GOLD", "")}
                </span>
              </div>
              <div className="mt-1 text-[10px] text-amber-300">
                <strong>Expected XAUUSD Effect:</strong> {news.breaking_focus.expected_market_effect}
              </div>
              <p className="mt-1 text-[10px] text-slate-400">
                {news.breaking_focus.extracted_summary}
              </p>
              <div className="mt-1 text-[9px] text-slate-500">
                {news.breaking_focus.source} · {news.breaking_focus.published_ist} ({news.breaking_focus.age_minutes}m ago)
              </div>
            </div>
          )}

          <div className="max-h-40 overflow-auto space-y-1 pr-1">
            {news.articles.slice(0, 8).map((art, i) => (
              <div
                key={i}
                className="flex items-start justify-between gap-2 border-t border-[#182030] pt-1 text-[10px]"
              >
                <div className="min-w-0">
                  <a
                    href={art.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-slate-200 hover:text-amber-300 font-medium block truncate"
                    title={art.extracted_summary}
                  >
                    {art.title}
                  </a>
                  <div className="text-slate-400 truncate">
                    {art.source} · {art.age_minutes}m ago — {art.expected_market_effect}
                  </div>
                </div>
                <span
                  className={`shrink-0 rounded border px-1 py-0.5 text-[9px] font-semibold tabular-nums ${impactPill(
                    art.impact
                  )}`}
                >
                  {art.impact === "BULLISH_FOR_GOLD"
                    ? `BULL ${art.impact_score >= 0 ? "+" : ""}${art.impact_score.toFixed(1)}`
                    : art.impact === "BEARISH_FOR_GOLD"
                    ? `BEAR ${art.impact_score.toFixed(1)}`
                    : art.impact === "MIXED_VOLATILITY"
                    ? "VOLATILE"
                    : "NEUTRAL"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {fundamentals.limitations && (
        <div className="rounded border border-[#222d42] bg-[#0b0e14] px-2 py-1 text-[10px] text-slate-400">
          {fundamentals.limitations}
        </div>
      )}

      {/* US & Federal Reserve Speeches Monitor */}
      {speeches && (
        <div className="rounded border border-[#222e44] bg-[#0b0e14] p-2 space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-slate-300">
              <Mic className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              US & Federal Reserve Speeches / Policy Remarks
            </span>
            <span
              className={`rounded border px-2 py-0.5 text-[10px] font-bold tabular-nums ${impactPill(
                speeches.overall_tone
              )}`}
            >
              TONE: {speeches.overall_tone} ({speeches.tone_score >= 0 ? "+" : ""}
              {speeches.tone_score.toFixed(2)})
            </span>
          </div>
          {speeches.top_speech && (
            <div className="rounded border border-[#2a3852] bg-[#111622] p-1.5 text-[10px]">
              <div className="flex items-start justify-between gap-2">
                <a
                  href={speeches.top_speech.url}
                  target="_blank"
                  rel="noreferrer"
                  className="font-semibold text-slate-100 hover:text-amber-300"
                >
                  {speeches.top_speech.title}
                </a>
                <span
                  className={`shrink-0 rounded border px-1 py-0.5 text-[9px] font-semibold ${impactPill(
                    speeches.top_speech.policy_tone
                  )}`}
                >
                  {speeches.top_speech.policy_tone}
                </span>
              </div>
              <div className="mt-0.5 text-amber-300">
                {speeches.top_speech.expected_market_effect}
              </div>
              <div className="mt-0.5 text-slate-500">
                {speeches.top_speech.speaker_or_source} · {speeches.top_speech.published_ist} ({speeches.top_speech.age_hours}h ago)
              </div>
            </div>
          )}
          <div className="max-h-28 overflow-auto space-y-1 pr-1">
            {speeches.speeches.slice(0, 6).map((sp, idx) => (
              <div
                key={idx}
                className="flex items-start justify-between gap-2 border-t border-[#182030] pt-1 text-[10px]"
              >
                <div className="min-w-0">
                  <a
                    href={sp.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-slate-200 hover:text-amber-300 block truncate"
                    title={sp.excerpt}
                  >
                    {sp.title}
                  </a>
                  <div className="text-slate-500 truncate">
                    {sp.category.replace("_", " ")} · {sp.speaker_or_source} · {sp.age_hours}h ago
                  </div>
                </div>
                <span
                  className={`shrink-0 rounded border px-1 py-0.5 text-[9px] font-semibold ${impactPill(
                    sp.policy_tone
                  )}`}
                >
                  {sp.policy_tone}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Economic Calendar Table */}
      <div className="table-wrapper max-h-44 overflow-auto rounded border border-[#1a2232]">
        <table className="w-full text-left text-[11px] tabular-nums">
          <thead className="sticky top-0 bg-[#151c2b] text-[10px] uppercase text-slate-400">
            <tr>
              <th className="px-2 py-1">Time (IST)</th>
              <th className="px-2 py-1">Event</th>
              <th className="px-2 py-1">Imp</th>
              <th className="px-2 py-1 text-right">Prev</th>
              <th className="px-2 py-1 text-right">Fcst</th>
              <th className="px-2 py-1 text-right">Act</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#182030]">
            {fundamentals.upcoming_events.length === 0 ? (
              <tr>
                <td colSpan={6} className="px-2 py-3 text-center text-slate-400">
                  No high/medium USD macro releases in feed window.
                </td>
              </tr>
            ) : (
              fundamentals.upcoming_events.slice(0, 12).map((ev, i) => (
                <tr key={i} className="hover:bg-[#161e2e]">
                  <td className="px-2 py-1 text-slate-300 whitespace-nowrap">
                    {ev.release_time_ist.replace(" IST", "")}
                  </td>
                  <td className="px-2 py-1 text-slate-100">{ev.title}</td>
                  <td className="px-2 py-1">
                    <span
                      className={`rounded px-1 text-[10px] font-semibold ${
                        ev.impact === "High"
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {ev.impact}
                    </span>
                  </td>
                  <td className="px-2 py-1 text-right text-slate-400">{ev.previous || "—"}</td>
                  <td className="px-2 py-1 text-right text-slate-300">{ev.forecast || "—"}</td>
                  <td className="px-2 py-1 text-right font-semibold text-emerald-300">
                    {ev.actual || "—"}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Recent Fed Monetary Policy RSS */}
      {fundamentals.fed_announcements.length > 0 && (
        <div>
          <div className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase text-slate-400 mb-1">
            <Calendar className="h-3 w-3" aria-hidden="true" />
            Federal Reserve Monetary Releases
          </div>
          <ul className="space-y-0.5 text-[11px] text-slate-300">
            {fundamentals.fed_announcements.slice(0, 3).map((f, idx) => (
              <li key={idx} className="truncate">
                • {f.title}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
};
