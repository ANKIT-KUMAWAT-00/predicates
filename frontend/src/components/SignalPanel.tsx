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

      {/* Actionable BUY & SELL Trigger Plans */}
      {(decision.buy_plan || decision.sell_plan) && (
        <div className="space-y-1.5">
          <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Execution Triggers (When to BUY / SELL)
          </div>
          {[decision.buy_plan, decision.sell_plan].map((plan) => {
            if (!plan) return null;
            const isBuy = plan.side === "BUY";
            const isActive = plan.status === "ACTIVE";
            return (
              <div
                key={plan.side}
                className={`rounded border p-2 text-[11px] tabular-nums ${
                  isActive
                    ? isBuy
                      ? "border-emerald-500/60 bg-emerald-500/10"
                      : "border-rose-500/60 bg-rose-500/10"
                    : "border-[#1d273b] bg-[#0b0e14]"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span
                    className={`font-bold ${
                      isBuy ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {isBuy ? "WHEN TO BUY" : "WHEN TO SELL"}
                  </span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      isActive
                        ? isBuy
                          ? "bg-emerald-500/25 text-emerald-200"
                          : "bg-rose-500/25 text-rose-200"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {plan.status} · 1:{plan.risk_reward_ratio.toFixed(1)}
                  </span>
                </div>
                <div className="text-slate-200 mb-1">{plan.trigger_condition}</div>
                <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[10px] text-slate-400">
                  <span>
                    Entry:{" "}
                    <strong className="text-slate-200">
                      {plan.entry_zone_low.toFixed(2)}–{plan.entry_zone_high.toFixed(2)}
                    </strong>
                  </span>
                  <span>
                    SL: <strong className="text-rose-300">{plan.stop_loss.toFixed(2)}</strong>
                  </span>
                  <span>
                    TP1:{" "}
                    <strong className="text-emerald-300">
                      {(plan.take_profit_1 ?? plan.take_profit).toFixed(2)}
                    </strong>
                    {plan.take_profit_1 && plan.take_profit !== plan.take_profit_1
                      ? ` (TP2 ${plan.take_profit.toFixed(2)})`
                      : ""}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Diagnostic Matrix */}
      <dl className="grid grid-cols-1 gap-1 text-[11px]">
        {[
          ["Spread", decision.spread_conditions],
          ["Manipulation", decision.manipulation_status || "CLEAR"],
          ["News Risk", decision.news_risk],
          ["News Focus", decision.breaking_news_focus || "—"],
          ["US Speeches", decision.speech_focus || "—"],
          ["Momentum", decision.momentum_status],
          ["S/R Levels", decision.support_resistance_summary],
          ["ML Ensemble", decision.ml_forecast_summary || "—"],
          ["Deep TCN-VAE", decision.deep_latent_summary || "—"],
          ["Self-Learning", decision.learning_summary || "—"],
        ].map(([k, v]) => (
          <div key={k} className="flex justify-between gap-2 border-b border-[#182030] py-0.5">
            <dt className="text-slate-400 shrink-0">{k}</dt>
            <dd className="text-right text-slate-200 truncate" title={v}>
              {v}
            </dd>
          </div>
        ))}
      </dl>

      {/* Supporting vs Opposing Reasons */}
      {decision.reasons_for.length > 0 && (
        <div>
          <div className="text-[10px] font-semibold uppercase text-emerald-400 mb-1">
            Supporting Evidence
          </div>
          <ul className="space-y-0.5 text-[11px] text-slate-300 list-disc pl-4">
            {decision.reasons_for.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>
      )}

      {decision.reasons_against.length > 0 && (
        <div>
          <div className="text-[10px] font-semibold uppercase text-rose-400 mb-1">
            Risk & Opposing Factors
          </div>
          <ul className="space-y-0.5 text-[11px] text-slate-300 list-disc pl-4">
            {decision.reasons_against.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Out-of-sample Calibration Notice */}
      <div className="rounded border border-[#222d42] bg-[#0b0e14] px-2 py-1.5 text-[11px] text-slate-400">
        <span className="font-semibold text-slate-300">OOS Calibration: </span>
        {decision.oos_calibrated_win_rate !== null && decision.oos_calibrated_win_rate !== undefined
          ? `${decision.oos_calibrated_win_rate}% (${decision.oos_sample_size} OOS trades) — `
          : ""}
        {decision.calibration_note}
      </div>
    </section>
  );
};
