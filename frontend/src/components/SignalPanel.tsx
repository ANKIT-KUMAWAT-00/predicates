import React from "react";
import { ArrowDownRight, ArrowUpRight, Ban, Clock } from "lucide-react";
import type { AnalysisResponse } from "../types/market";

interface SignalPanelProps {
  decision: AnalysisResponse["decision"] | null;
}

export const SignalPanel: React.FC<SignalPanelProps> = ({ decision }) => {
  if (!decision) {
    return (
      <section className="rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs text-slate-400">
        Computing AI Decision Engine...
      </section>
    );
  }

  const badgeConfig = {
    BUY: {
      cls: "border-emerald-500/50 bg-emerald-500/20 text-emerald-300",
      Icon: ArrowUpRight,
    },
    SELL: {
      cls: "border-rose-500/50 bg-rose-500/20 text-rose-300",
      Icon: ArrowDownRight,
    },
    WAIT: {
      cls: "border-amber-500/40 bg-amber-500/15 text-amber-300",
      Icon: Clock,
    },
    "NO TRADE": {
      cls: "border-slate-500/50 bg-slate-600/20 text-slate-300",
      Icon: Ban,
    },
  }[decision.decision];

  const Icon = badgeConfig.Icon;

  return (
    <section
      aria-label="AI Trading Signal Panel"
      className="flex flex-col gap-2.5 rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[#1e2636] pb-2">
        <h2 className="text-[11px] font-bold uppercase tracking-wider text-slate-300">
          AI Decision Engine
        </h2>
        <span
          className={`inline-flex items-center gap-1 rounded border px-2.5 py-0.5 text-xs font-bold ${badgeConfig.cls}`}
        >
          <Icon className="h-3.5 w-3.5" aria-hidden="true" />
          {decision.decision}
        </span>
      </div>

      {/* Execution Levels */}
      <div className="grid grid-cols-2 gap-1.5 tabular-nums">
        <div className="rounded bg-[#0b0e14] px-2 py-1.5 border border-[#1a2232]">
          <div className="text-[10px] text-slate-400">Entry Zone</div>
          <div className="font-semibold text-slate-100">
            {decision.entry_zone_low && decision.entry_zone_high
              ? `${decision.entry_zone_low.toFixed(2)} – ${decision.entry_zone_high.toFixed(2)}`
              : "—"}
          </div>
        </div>
        <div className="rounded bg-[#0b0e14] px-2 py-1.5 border border-[#1a2232]">
          <div className="text-[10px] text-slate-400">Risk : Reward</div>
          <div className="font-semibold text-amber-300">
            {decision.risk_reward_ratio ? `1 : ${decision.risk_reward_ratio.toFixed(2)}` : "—"}
          </div>
        </div>
        <div className="rounded bg-[#0b0e14] px-2 py-1.5 border border-[#1a2232]">
          <div className="text-[10px] text-slate-400">Stop-Loss (Invalidation)</div>
          <div className="font-semibold text-rose-400">
            {decision.stop_loss ? decision.stop_loss.toFixed(2) : "—"}
            {decision.invalidation_level ? ` (${decision.invalidation_level.toFixed(2)})` : ""}
          </div>
        </div>
        <div className="rounded bg-[#0b0e14] px-2 py-1.5 border border-[#1a2232]">
          <div className="text-[10px] text-slate-400">Take-Profit (TP1 / TP2)</div>
          <div className="font-semibold text-emerald-400">
            {decision.take_profit_1 ? decision.take_profit_1.toFixed(2) : decision.take_profit ? decision.take_profit.toFixed(2) : "—"}
            {decision.take_profit && decision.take_profit_1 && decision.take_profit !== decision.take_profit_1
              ? ` / ${decision.take_profit.toFixed(2)}`
              : ""}
          </div>
        </div>
      </div>

