import React from "react";
import { Cpu } from "lucide-react";
import type { AnalysisResponse } from "../types/market";

interface MLMonitorPanelProps {
  analysis: AnalysisResponse | null;
}

export const MLMonitorPanel: React.FC<MLMonitorPanelProps> = ({ analysis }) => {
  if (!analysis) {
    return (
      <section className="rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs text-slate-400">
        Loading ML Monitoring & Backtest...
      </section>
    );
  }

  const { regime, anomaly, support_resistance, backtest_summary, ml_forecast, learner, manipulation, deep_unsupervised } = analysis;

  return (
    <section
      aria-label="ML Monitoring & Walk-Forward Backtest Panel"
      className="flex flex-col gap-2.5 rounded-lg border border-[#1e2636] bg-[#111622] p-3 text-xs"
    >
      <div className="flex items-center justify-between border-b border-[#1e2636] pb-2">
        <h2 className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-300">
          <Cpu className="h-3.5 w-3.5 text-purple-400" aria-hidden="true" />
          ML Monitoring & Validation
        </h2>
        <span
          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
            regime.model_health === "HEALTHY"
              ? "bg-emerald-500/15 text-emerald-300"
              : "bg-amber-500/15 text-amber-300"
          }`}
        >
          {regime.model_health}
        </span>
      </div>

