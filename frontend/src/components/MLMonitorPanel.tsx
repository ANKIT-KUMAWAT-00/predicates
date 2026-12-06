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

      {/* Deep Unsupervised TCN-VAE + Contrastive BayesianGMM */}
      {deep_unsupervised && (
        <div className="rounded border border-[#2d2647] bg-[#0b0e14] p-2 text-[11px] tabular-nums space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-purple-300">
              Deep TCN-VAE + BayesianGMM ({deep_unsupervised.latent_dim}D Latent)
            </span>
            <span
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                deep_unsupervised.cluster_edge_verified
                  ? "bg-emerald-500/20 text-emerald-300"
                  : deep_unsupervised.cluster_archetype === "CHOP_MANIPULATION_CLUSTER"
                  ? "bg-rose-500/20 text-rose-300"
                  : "bg-slate-800 text-slate-300"
              }`}
            >
              C#{deep_unsupervised.active_cluster} · {(deep_unsupervised.cluster_posterior_prob * 100).toFixed(0)}%
            </span>
          </div>
          <div className="text-[10px] text-slate-200 font-semibold">
            {deep_unsupervised.cluster_archetype.replaceAll("_", " ")}
            {deep_unsupervised.is_novel_regime_shift && (
              <span className="ml-2 text-amber-300">· NOVELTY SHIFT</span>
            )}
          </div>
          <div className="text-[10px] text-slate-400">
            Chop Rate: <strong className="text-slate-200">{(deep_unsupervised.cluster_chop_rate * 100).toFixed(0)}%</strong>
            {" · "}Cluster MFE: <strong className="text-sky-300">{deep_unsupervised.cluster_median_mfe_atr.toFixed(2)} ATR</strong>
            {" · "}VAE MSE: {deep_unsupervised.vae_recon_mse.toFixed(3)} / p95 {deep_unsupervised.vae_mse_p95.toFixed(3)}
            {deep_unsupervised.cluster_oos_hit_rate !== null && deep_unsupervised.cluster_oos_hit_rate !== undefined
              ? ` · OOS Hit: ${deep_unsupervised.cluster_oos_hit_rate}% (${deep_unsupervised.cluster_oos_samples})`
              : ""}
          </div>
        </div>
      )}

      {/* Causal GBDT + PyTorch GRU Directional Forecaster */}
      {ml_forecast && (
        <div className="rounded border border-[#243047] bg-[#0b0e14] p-2 text-[11px] tabular-nums">
          <div className="flex items-center justify-between gap-2 mb-1">
            <span className="font-bold text-slate-200">
              GBDT + PyTorch GRU ({ml_forecast.horizon_bars}-bar)
            </span>
            <span
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                ml_forecast.edge_verified
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-amber-500/15 text-amber-300"
              }`}
            >
              {ml_forecast.edge_verified ? "EDGE VERIFIED" : ml_forecast.model_status}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1 text-center mb-1">
            <div className="rounded bg-[#111622] py-1">
              <div className="text-[10px] text-slate-400">P(UP)</div>
              <div className="font-bold text-emerald-400">{(ml_forecast.prob_up * 100).toFixed(0)}%</div>
            </div>
            <div className="rounded bg-[#111622] py-1">
              <div className="text-[10px] text-slate-400">P(NEUT)</div>
              <div className="font-bold text-slate-300">{(ml_forecast.prob_neutral * 100).toFixed(0)}%</div>
            </div>
            <div className="rounded bg-[#111622] py-1">
              <div className="text-[10px] text-slate-400">P(DOWN)</div>
              <div className="font-bold text-rose-400">{(ml_forecast.prob_down * 100).toFixed(0)}%</div>
            </div>
          </div>
          <div className="text-[10px] text-slate-400">
            OOS Precision:{" "}
            <strong className="text-slate-200">
              {ml_forecast.oos_directional_precision !== null &&
              ml_forecast.oos_directional_precision !== undefined
                ? `${ml_forecast.oos_directional_precision}%`
                : "N/A"}
            </strong>{" "}
            ({ml_forecast.oos_directional_signals} signals) · Drivers:{" "}
            {ml_forecast.top_drivers.join(", ") || "—"}
          </div>
        </div>
      )}

      {/* HMM / K-Means / Anomaly / Change-points */}
      <div className="grid grid-cols-2 gap-1.5 text-[11px] tabular-nums">
        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">HMM Regime & Entropy</div>
          <div className="font-semibold text-slate-100">
            State #{regime.hmm_state} · H={regime.hmm_entropy.toFixed(2)}
          </div>
          <div className="text-[10px] text-slate-400">{regime.kmeans_label}</div>
        </div>

        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">IsolationForest & Autoencoder</div>
          <div
            className={`font-semibold ${
              anomaly.is_anomalous_now ? "text-amber-300" : "text-emerald-300"
            }`}
          >
            {anomaly.is_anomalous_now ? "ANOMALY FLAGGED" : "NORMAL"}
          </div>
          <div className="text-[10px] text-slate-400">
            AE MSE {anomaly.current_ae_mse.toFixed(3)} / p95 {anomaly.ae_threshold_p95.toFixed(3)}
          </div>
        </div>

        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">Change-Point (PELT / CUSUM)</div>
          <div className="font-semibold text-slate-100">
            {regime.bars_since_last_changepoint !== null &&
            regime.bars_since_last_changepoint !== undefined
              ? `${regime.bars_since_last_changepoint} bars ago`
              : "None recent"}
          </div>
          <div className="text-[10px] text-slate-400">
            {regime.changepoints.length} shift(s) in window
          </div>
        </div>

        <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
          <div className="text-[10px] text-slate-400">
            {support_resistance.method} S/R Clusters
          </div>
          <div className="font-semibold text-slate-100">
            {support_resistance.zones.length} scored zones
          </div>
          <div className="text-[10px] text-slate-400">
            ATR(14) = {support_resistance.atr14.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Top S/R Zones Table */}
      <div className="max-h-36 overflow-auto rounded border border-[#1a2232]">
        <table className="w-full text-left text-[11px] tabular-nums">
          <thead className="sticky top-0 bg-[#151c2b] text-[10px] uppercase text-slate-400">
            <tr>
              <th className="px-2 py-1">Zone</th>
              <th className="px-2 py-1 text-right">Range</th>
              <th className="px-2 py-1 text-right">Touch</th>
              <th className="px-2 py-1 text-right">Score</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#182030]">
            {support_resistance.zones.slice(0, 6).map((z) => (
              <tr key={z.id}>
                <td
                  className={`px-2 py-1 font-semibold uppercase ${
                    z.zone_type === "support"
                      ? "text-emerald-400"
                      : z.zone_type === "resistance"
                      ? "text-rose-400"
                      : "text-amber-300"
                  }`}
                >
                  {z.zone_type}
                </td>
                <td className="px-2 py-1 text-right text-slate-200">
                  {z.low.toFixed(1)}–{z.high.toFixed(1)}
                </td>
                <td className="px-2 py-1 text-right text-slate-300">{z.touches}</td>
                <td className="px-2 py-1 text-right font-semibold text-sky-300">
                  {z.score.toFixed(1)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Walk-Forward Backtest Summary */}
      <div className="rounded border border-[#1a2232] bg-[#0b0e14] p-2">
        <div className="flex items-center justify-between mb-1">
          <span className="text-[10px] font-bold uppercase text-slate-400">
            Walk-Forward Validation ({backtest_summary.walk_forward_folds} folds · sp{" "}
            {backtest_summary.spread_assumed.toFixed(2)})
          </span>
          <span className="text-[10px] text-slate-500">
            {backtest_summary.total_bars_tested} bars
          </span>
        </div>
        <div className="grid grid-cols-3 gap-1 text-[10px] tabular-nums">
          {[
            backtest_summary.overall,
            backtest_summary.normal_periods,
            backtest_summary.high_vol_news_periods,
          ].map((m) => (
            <div key={m.label} className="rounded bg-[#111622] p-1.5 border border-[#1c2538]">
              <div className="text-slate-400 truncate">{m.label}</div>
              <div className="font-semibold text-slate-100">
                {m.total_trades}t · WR {m.win_rate.toFixed(0)}%
              </div>
              <div className="text-slate-400">
                PF {m.profit_factor.toFixed(2)} · DD {m.max_drawdown_pct.toFixed(1)}%
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Regime Evidence */}
      <ul className="space-y-0.5 text-[10px] text-slate-400 list-disc pl-4">
        {regime.evidence.slice(0, 3).map((e, i) => (
          <li key={i}>{e}</li>
        ))}
      </ul>
    </section>
  );
};
