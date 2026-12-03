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


