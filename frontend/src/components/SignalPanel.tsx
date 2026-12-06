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

