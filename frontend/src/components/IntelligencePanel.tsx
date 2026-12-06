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

