import React from "react";
import { AlertOctagon, Layers, ShieldAlert } from "lucide-react";
import type { AnalysisResponse } from "../types/market";

interface IntelligencePanelProps {
  analysis: AnalysisResponse | null;
}

export const IntelligencePanel: React.FC<IntelligencePanelProps> = ({ analysis }) => {
  if (!analysis) {
    return (
      <section className="rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs text-slate-400">
        Loading Market Intelligence...
      </section>
    );
  }

  const { regime, market_structure, breakout, retest, fakeout, mtf } = analysis;

  const riskBadge = {
    LOW: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    MODERATE: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    HIGH: "bg-orange-500/15 text-orange-300 border-orange-500/40",
    EXTREME: "bg-rose-500/20 text-rose-300 border-rose-500/50",
  }[fakeout.risk_level];

  return (
    <section
      aria-label="Market Intelligence Panel"
      className="flex flex-col gap-2.5 rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs"
    >
      <div className="flex items-center justify-between border-b border-[#1e2636] pb-2">
        <h2 className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-300">
          <Layers className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
          Market Intelligence
        </h2>
        <span className="text-[11px] text-slate-400">{analysis.timeframe.toUpperCase()}</span>
      </div>

      {/* Key States */}
      <div className="grid grid-cols-2 gap-1.5 text-[11px]">
        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">Regime (HMM)</div>
          <div className="font-semibold text-sky-300">{regime.regime.replaceAll("_", " ")}</div>
        </div>
        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">Volatility Pct</div>
          <div className="font-semibold text-slate-200 tabular-nums">
            {regime.volatility_percentile.toFixed(0)}th pct ({retest.volatility_state})
          </div>
        </div>
        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">Market Structure</div>
          <div className="font-semibold text-slate-100">{market_structure.trend_structure}</div>
          <div className="text-[10px] text-slate-400 truncate">
            {market_structure.sequence.slice(-5).join(" → ") || "—"}
          </div>
        </div>
        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">Fakeout Risk</div>
          <span className={`mt-0.5 inline-block rounded border px-1.5 py-0.5 text-[10px] font-bold ${riskBadge}`}>
            {fakeout.risk_level} · {fakeout.trap_detected}
          </span>
        </div>
      </div>

      {/* Breakout / Retest / Liquidity Sweeps */}
      <dl className="space-y-1 text-[11px]">
        <div className="flex justify-between gap-2 border-b border-[#182030] py-0.5">
          <dt className="text-slate-400">Breakout</dt>
          <dd className="text-right text-slate-200">
            {breakout.latest_breakout
              ? `${breakout.latest_breakout.direction} ${breakout.latest_breakout.status} (${breakout.latest_breakout.level_price.toFixed(2)})`
              : "NONE"}
          </dd>
        </div>
        <div className="flex justify-between gap-2 border-b border-[#182030] py-0.5">
          <dt className="text-slate-400">Retest</dt>
          <dd className="text-right text-slate-200">
            {retest.status !== "NONE"
              ? `${retest.direction.replace("_", " ")} (${retest.status})`
              : "NONE"}
          </dd>
        </div>
        <div className="flex justify-between gap-2 border-b border-[#182030] py-0.5">
          <dt className="text-slate-400">Liquidity Sweeps</dt>
          <dd className="text-right text-amber-300">
            {fakeout.liquidity_sweeps_count} recent
          </dd>
        </div>
      </dl>

      {fakeout.liquidity_sweeps_count > 0 && (
        <div className="flex items-start gap-1.5 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-[11px] text-amber-200">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{fakeout.sweep_guidance}</span>
        </div>
      )}

      {/* Multi-Timeframe Alignment */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <span className="text-[10px] font-bold uppercase text-slate-400">
            Multi-Timeframe Alignment
          </span>
          <span
            className={`text-[10px] font-semibold ${
              mtf.conflict_detected ? "text-amber-300" : "text-emerald-300"
            }`}
          >
            {mtf.alignment_state.replaceAll("_", " ")}
          </span>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {mtf.biases.map((b) => (
            <div
              key={b.timeframe}
              className="rounded border border-[#1a2232] bg-[#0b0e14] p-1.5 text-center"
            >
              <div className="text-[10px] text-slate-400 uppercase">{b.timeframe}</div>
              <div
                className={`text-[11px] font-bold ${
                  b.structure === "BULLISH"
                    ? "text-emerald-400"
                    : b.structure === "BEARISH"
                    ? "text-rose-400"
                    : "text-slate-300"
                }`}
              >
                {b.structure}
              </div>
            </div>
          ))}
        </div>
        {mtf.conflict_detected && (
          <div className="mt-1.5 flex items-start gap-1.5 rounded border border-sky-500/30 bg-sky-500/10 px-2 py-1 text-[11px] text-sky-200">
            <AlertOctagon className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
            <span>{mtf.explanation}</span>
          </div>
        )}
      </div>
    </section>
  );
};
