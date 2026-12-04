from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from anomaly_detection.engine import detect_anomalies
from backtesting.engine import run_walk_forward_backtest
from breakout_detection.engine import detect_breakouts
from config import get_settings
from data_processing.processor import candles_to_dataframe
from data_processing.storage import MarketStorage
from decision_engine.engine import evaluate_decision
from decision_engine.learner import build_setup_feature_vector, evaluate_and_learn
from fakeout_detection.engine import detect_fakeouts
from fakeout_detection.manipulation import detect_manipulation_zone
from fundamental_analysis.engine import FundamentalAnalysisOutput, fetch_fundamentals
from indicators.technical import build_chart_overlays, compute_indicators_df
from market_data.manager import MarketDataManager
from market_data.models import Candle, Timeframe
from market_structure.engine import analyze_market_structure
from market_structure.mtf import analyze_multi_timeframe
from regime_detection.deep_unsupervised import run_deep_unsupervised
from regime_detection.engine import analyze_market_regime
from regime_detection.forecaster import run_ml_forecaster
from retest_detection.engine import analyze_retest
from support_resistance.engine import cluster_support_resistance


class SwitchProviderRequest(BaseModel):
    provider_id: str
    symbol: Optional[str] = None


settings = get_settings()
storage = MarketStorage(database_url=settings.database_url, redis_url=settings.redis_url)
market_manager = MarketDataManager(settings=settings, storage=storage)

_fundamentals_cache: Optional[FundamentalAnalysisOutput] = None
_fundamentals_cached_at: float = 0.0
_analysis_cache: Dict[tuple, tuple[float, Dict[str, Any]]] = {}


async def get_cached_fundamentals(force: bool = False) -> FundamentalAnalysisOutput:
    global _fundamentals_cache, _fundamentals_cached_at
    now = datetime.now(timezone.utc).timestamp()
    if force or _fundamentals_cache is None or (now - _fundamentals_cached_at) > 120.0:
        _fundamentals_cache = await fetch_fundamentals(settings)
        _fundamentals_cached_at = now
    return _fundamentals_cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    await storage.init()
    await market_manager.start()
    try:
        yield
    finally:
        await market_manager.stop()
        await storage.close()


app = FastAPI(
    title="XAUUSD Quant Market Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
async def health():
    status = market_manager.get_status()
    return {
        "ok": True,
        "status": status.model_dump(),
    }


@app.get("/api/v1/providers")
async def list_providers():
    await market_manager.refresh_providers()
    return {
        "status": market_manager.get_status().model_dump(),
        "providers": [p.model_dump() for p in market_manager.provider_infos.values()],
    }


@app.post("/api/v1/provider")
async def switch_provider(payload: SwitchProviderRequest):
    try:
        status = await market_manager.switch_provider(payload.provider_id, payload.symbol)
        return {"ok": True, "status": status.model_dump()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/v1/quote")
async def get_latest_quote():
    return {
        "quote": market_manager.last_quote.model_dump() if market_manager.last_quote else None,
        "spot_reference": (
            market_manager.spot_reference_quote.model_dump()
            if market_manager.spot_reference_quote
            else None
        ),
        "status": market_manager.get_status().model_dump(),
    }


@app.get("/api/v1/candles")
async def get_candles(
    timeframe: Timeframe = Query(Timeframe.M5),
    limit: int = Query(500, ge=10, le=2000),
    provider_id: Optional[str] = Query(None),
    symbol: Optional[str] = Query(None),
    refresh: bool = Query(False),
):
    try:
        candles, quality = await market_manager.get_candles(
            timeframe=timeframe,
            limit=limit,
            provider_id=provider_id,
            symbol=symbol,
            force_refresh=refresh,
        )
        overlays = build_chart_overlays(candles)
        return {
            "provider": provider_id or market_manager.active_provider_id,
            "symbol": symbol or market_manager.active_symbol,
            "timeframe": timeframe.value,
            "candles": [c.model_dump() for c in candles],
            "quality": quality.model_dump(),
            "indicators": overlays,
            "status": market_manager.get_status().model_dump(),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch candles: {exc}") from exc


@app.get("/api/v1/fundamentals")
async def get_fundamentals(refresh: bool = Query(False)):
    data = await get_cached_fundamentals(force=refresh)
    return data.model_dump()


@app.get("/api/v1/backtest")
async def get_backtest(
    timeframe: Timeframe = Query(Timeframe.M5),
    limit: int = Query(500, ge=90, le=2000),
    spread: Optional[float] = Query(None),
):
    candles, _ = await market_manager.get_candles(timeframe=timeframe, limit=limit)
    q = market_manager.last_quote
    assumed_spread = spread if spread is not None else (max(0.05, q.spread) if q and q.spread > 0 else 0.50)
    fundamentals = await get_cached_fundamentals(force=False)
    news_ts: List[int] = []
    for ev in fundamentals.upcoming_events:
        try:
            dt = datetime.fromisoformat(ev.release_time_utc)
            if ev.impact == "High":
                news_ts.append(int(dt.timestamp()))
        except Exception:
            pass
    bt = run_walk_forward_backtest(
        candles=candles,
        timeframe=timeframe,
        spread=assumed_spread,
        high_impact_timestamps=news_ts,
    )
    return bt.model_dump()


@app.get("/api/v1/analysis")
async def get_full_analysis(
    timeframe: Timeframe = Query(Timeframe.M5),
    limit: int = Query(400, ge=20, le=1500),
    use_hdbscan: bool = Query(False),
    force: bool = Query(False),
):
    # Fetch active timeframe + MTF timeframes (1m, 5m, 15m, 1h) in parallel
    mtf_tfs = [Timeframe.M1, Timeframe.M5, Timeframe.M15, Timeframe.H1]
    all_tfs = list(dict.fromkeys([timeframe] + mtf_tfs))

    results = await asyncio.gather(
        *(market_manager.get_candles(tf, limit=limit) for tf in all_tfs),
        return_exceptions=True,
    )
    candles_by_tf: Dict[Timeframe, List[Candle]] = {}
    for tf, res in zip(all_tfs, results):
        if isinstance(res, Exception):
            candles_by_tf[tf] = []
        else:
            candles_by_tf[tf] = res[0]

    candles = candles_by_tf.get(timeframe, [])
    # Anchor structure, S/R, ML, and learner on closed candles so live forming ticks don't shift targets!
    closed_candles = candles[:-1] if len(candles) > 30 and not candles[-1].is_closed else candles
    last_closed_ts = closed_candles[-1].time if closed_candles else 0
    cache_key = (
        market_manager.active_provider_id,
        market_manager.active_symbol,
        timeframe.value,
        use_hdbscan,
        last_closed_ts,
        len(closed_candles),
    )
    now_ts = datetime.now(timezone.utc).timestamp()
    if not force and cache_key in _analysis_cache:
        cached_at, cached_payload = _analysis_cache[cache_key]
        if (now_ts - cached_at) < 45.0:
            return cached_payload
    overlays = build_chart_overlays(candles)
    structure = analyze_market_structure(closed_candles, timeframe)
    sr = cluster_support_resistance(closed_candles, timeframe, swings=structure.swings, use_hdbscan=use_hdbscan)
    breakouts = detect_breakouts(candles, sr.zones, timeframe)
    retest = analyze_retest(candles, breakouts.latest_breakout, timeframe)
    fakeout = detect_fakeouts(closed_candles, structure, breakouts, timeframe)
    manipulation = detect_manipulation_zone(closed_candles, timeframe)
    regime = analyze_market_regime(closed_candles, timeframe)
    anomaly = detect_anomalies(closed_candles, timeframe)

    mtf_structs = {
        tf: analyze_market_structure(
            (candles_by_tf.get(tf, [])[:-1] if len(candles_by_tf.get(tf, [])) > 30 and not candles_by_tf.get(tf, [])[-1].is_closed else candles_by_tf.get(tf, [])),
            tf,
        )
        for tf in mtf_tfs
    }
    mtf = analyze_multi_timeframe(candles_by_tf, mtf_structs)
    fundamentals = await get_cached_fundamentals(force=False)

    q = market_manager.last_quote
    assumed_spread = max(0.05, q.spread) if q and q.spread > 0 else 0.50
    ml_forecast, deep_unsup = await asyncio.gather(
        asyncio.to_thread(run_ml_forecaster, closed_candles, timeframe, assumed_spread),
        asyncio.to_thread(run_deep_unsupervised, closed_candles, timeframe, assumed_spread),
    )

    # Extract current 6D feature vector & run persistent Mistake-Memory Learner
    curr_features = [0.5, 0.0, 0.0, 0.0, 0.5, 2.0]
    if len(closed_candles) >= 25:
        ind_df = compute_indicators_df(candles_to_dataframe(closed_candles))
        curr_features = build_setup_feature_vector(
            ind_df,
            len(ind_df) - 1,
            sr.nearest_resistance.low if sr.nearest_resistance else None,
            sr.nearest_support.high if sr.nearest_support else None,
        )
    learner = await evaluate_and_learn(
        storage=storage,
        provider=market_manager.active_provider_id,
        symbol=market_manager.active_symbol,
        candles=closed_candles,
        timeframe=timeframe,
        current_features=curr_features,
        nearest_sup_price=sr.nearest_support.high if sr.nearest_support else None,
        nearest_res_price=sr.nearest_resistance.low if sr.nearest_resistance else None,
    )

    # Run causal OOS walk-forward calibration if enough candles exist
    bt = run_walk_forward_backtest(closed_candles, timeframe, spread=assumed_spread)
    oos_cal = {
        "total_trades": bt.overall.total_trades,
        "win_rate": bt.overall.win_rate,
        "profit_factor": bt.overall.profit_factor,
        "spread_cost": bt.spread_assumed,
    }

    curr_price = candles[-1].close if candles else (q.mid if q else 0.0)
    atr14 = float(overlays.get("latest", {}).get("atr14") or 1.0)
    decision = evaluate_decision(
        current_price=curr_price,
        atr14=atr14,
        indicators_latest=overlays.get("latest", {}),
        structure=structure,
        sr=sr,
        breakout=breakouts,
        retest=retest,
        fakeout=fakeout,
        regime=regime,
        anomaly=anomaly,
        mtf=mtf,
        fundamentals=fundamentals,
        quote=q,
        oos_calibration=oos_cal,
        ml_forecast=ml_forecast,
        manipulation=manipulation,
        learner=learner,
        deep_unsupervised=deep_unsup,
    )

    # Record live BUY/SELL predictions to SQLite so future bars resolve & teach the learner
    if decision.decision in {"BUY", "SELL"} and candles and decision.stop_loss and (decision.take_profit_1 or decision.take_profit):
        await storage.record_signal_prediction(
            provider=market_manager.active_provider_id,
            symbol=market_manager.active_symbol,
            timeframe=timeframe.value,
            side=decision.decision,
            entry_time=candles[-1].time,
            entry_price=curr_price,
            sl=decision.stop_loss,
            tp=decision.take_profit_1 or decision.take_profit or curr_price,
            atr=max(atr14, 0.1),
            features=curr_features,
        )

    # Build chart markers (swings, breakouts, retests, fakeouts, BUY/SELL)
    markers: List[Dict[str, Any]] = []
    for sp in structure.swings[-8:]:
        markers.append(
            {
                "time": sp.time,
                "position": "aboveBar" if sp.kind == "high" else "belowBar",
                "color": "#94a3b8",
                "shape": "circle",
                "text": sp.label,
            }
        )
    for bo in breakouts.recent_breakouts[-4:]:
        markers.append(
            {
                "time": bo.breakout_time,
                "position": "belowBar" if bo.direction == "BULLISH" else "aboveBar",
                "color": "#10b981" if bo.direction == "BULLISH" else "#ef4444",
                "shape": "arrowUp" if bo.direction == "BULLISH" else "arrowDown",
                "text": f"BO:{bo.status[:4]}",
            }
        )
    if retest.confirmation_time and retest.status == "SUCCESSFUL":
        markers.append(
            {
                "time": retest.confirmation_time,
                "position": "belowBar" if retest.direction == "BULLISH_RETEST" else "aboveBar",
                "color": "#38bdf8",
                "shape": "square",
                "text": "RETEST OK",
            }
        )
    for fk in fakeout.recent_fakeouts[-3:]:
        markers.append(
            {
                "time": fk.time,
                "position": "aboveBar" if fk.trap_type == "BULL_TRAP" else "belowBar",
                "color": "#f59e0b",
                "shape": "circle",
                "text": "TRAP",
            }
        )
    if decision.decision in {"BUY", "SELL"} and candles:
        markers.append(
            {
                "time": candles[-1].time,
                "position": "belowBar" if decision.decision == "BUY" else "aboveBar",
                "color": "#22c55e" if decision.decision == "BUY" else "#f43f5e",
                "shape": "arrowUp" if decision.decision == "BUY" else "arrowDown",
                "text": decision.decision,
            }
        )

    # Key horizontal levels (PDH/PDL, Sessions, Active SL/TP)
    key_levels: List[Dict[str, Any]] = []
    slv = structure.session_levels
    if slv.prev_day_high:
        key_levels.append({"label": "PDH", "price": slv.prev_day_high, "color": "#f59e0b", "lineStyle": "dotted"})
    if slv.prev_day_low:
        key_levels.append({"label": "PDL", "price": slv.prev_day_low, "color": "#f59e0b", "lineStyle": "dotted"})
    if slv.prev_london_high:
        key_levels.append({"label": "LDN H", "price": slv.prev_london_high, "color": "#38bdf8", "lineStyle": "dotted"})
    if slv.prev_london_low:
        key_levels.append({"label": "LDN L", "price": slv.prev_london_low, "color": "#38bdf8", "lineStyle": "dotted"})
    if decision.stop_loss:
        key_levels.append({"label": "SL", "price": decision.stop_loss, "color": "#f43f5e", "lineStyle": "solid"})
    if decision.take_profit_1:
        key_levels.append({"label": "TP1", "price": decision.take_profit_1, "color": "#22c55e", "lineStyle": "solid"})
    if decision.take_profit and decision.take_profit != decision.take_profit_1:
        key_levels.append({"label": "TP2", "price": decision.take_profit, "color": "#10b981", "lineStyle": "dashed"})
    if manipulation.in_manipulation_zone and manipulation.zone_high and manipulation.zone_low:
        key_levels.append({"label": "MANIP H", "price": manipulation.zone_high, "color": "#a855f7", "lineStyle": "dashed"})
        key_levels.append({"label": "MANIP L", "price": manipulation.zone_low, "color": "#a855f7", "lineStyle": "dashed"})

    payload = {
        "timeframe": timeframe.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "market_structure": structure.model_dump(),
        "support_resistance": sr.model_dump(),
        "breakout": breakouts.model_dump(),
        "retest": retest.model_dump(),
        "fakeout": fakeout.model_dump(),
        "manipulation": manipulation.model_dump(),
        "regime": regime.model_dump(),
        "ml_forecast": ml_forecast.model_dump(),
        "deep_unsupervised": deep_unsup.model_dump(),
        "learner": learner.model_dump(),
        "anomaly": anomaly.model_dump(),
        "mtf": mtf.model_dump(),
        "fundamentals": fundamentals.model_dump(),
        "decision": decision.model_dump(),
        "backtest_summary": bt.model_dump(),
        "chart_markers": markers,
        "key_levels": key_levels,
    }
    _analysis_cache[cache_key] = (datetime.now(timezone.utc).timestamp(), payload)
    if len(_analysis_cache) > 16:
        _analysis_cache.clear()
    return payload


@app.websocket("/ws/market")
async def ws_market(websocket: WebSocket):
    await websocket.accept()
    queue = market_manager.subscribe()
    try:
        await websocket.send_json(
            {
                "type": "snapshot",
                "quote": market_manager.last_quote.model_dump() if market_manager.last_quote else None,
                "spot_reference": (
                    market_manager.spot_reference_quote.model_dump()
                    if market_manager.spot_reference_quote
                    else None
                ),
                "status": market_manager.get_status().model_dump(),
            }
        )

        async def _reader():
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_json({"type": "pong"})

        reader_task = asyncio.create_task(_reader())
        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        finally:
            reader_task.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        market_manager.unsubscribe(queue)
