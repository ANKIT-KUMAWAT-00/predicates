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

      {/* Self-Learning Mistake Memory & Manipulation Zone Monitor */}
      {learner && (
        <div className="rounded border border-[#243047] bg-[#0b0e14] p-2 text-[11px] tabular-nums space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-slate-200">
              Mistake-Memory Learner ({learner.total_lessons} lessons · {learner.db_live_lessons} live DB)
            </span>
            <span className="text-[10px] text-sky-300 font-semibold">
              Adapted TP {learner.learned_tp_atr.toFixed(2)} ATR · SL {learner.learned_sl_atr.toFixed(2)} ATR
            </span>
          </div>
          <div className="text-[10px] text-slate-400">
            Historical Win Rate: <strong className="text-slate-200">{learner.learned_win_rate ?? "N/A"}%</strong>
            {manipulation && (
              <>
                {" · "}
                Manipulation:{" "}
                <strong className={manipulation.in_manipulation_zone ? "text-purple-300" : "text-emerald-300"}>
                  {manipulation.in_manipulation_zone
                    ? `TRAPPED (${manipulation.zone_low?.toFixed(1)}–${manipulation.zone_high?.toFixed(1)})`
                    : `CLEAR (ER=${manipulation.efficiency_ratio.toFixed(2)})`}
                </strong>
              </>
            )}
          </div>
          {learner.recent_lessons.length > 0 && (
            <div className="flex flex-wrap gap-1 pt-0.5">
              {learner.recent_lessons.slice(-4).map((ls, i) => (
                <span
                  key={i}
                  className={`rounded border px-1.5 py-0.5 text-[9px] ${
                    ls.outcome === "WIN"
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-rose-500/40 bg-rose-500/10 text-rose-300"
                  }`}
                >
                  {ls.side} {ls.outcome} (MFE {ls.mfe_atr.toFixed(1)}R)
                </span>
              ))}
            </div>
          )}
        </div>
      )}

