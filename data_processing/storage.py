from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from sqlalchemy import Boolean, Float, Index, Integer, String, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from market_data.models import Candle, Timeframe


class Base(DeclarativeBase):
    pass


class CandleRow(Base):
    __tablename__ = "candles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(40), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    time: Mapped[int] = mapped_column(Integer, nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, default=0.0)
    tick_count: Mapped[int] = mapped_column(Integer, default=1)
    is_closed: Mapped[bool] = mapped_column(Boolean, default=True)

    __table_args__ = (
        Index("ix_candle_unique", "provider", "symbol", "timeframe", "time", unique=True),
    )


class SignalOutcomeRow(Base):
    __tablename__ = "signal_outcomes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(40), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    entry_time: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    sl: Mapped[float] = mapped_column(Float, nullable=False)
    tp: Mapped[float] = mapped_column(Float, nullable=False)
    atr: Mapped[float] = mapped_column(Float, nullable=False)
    features_json: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="PENDING")  # PENDING | WIN | LOSS | TIMEOUT
    mfe_atr: Mapped[float] = mapped_column(Float, default=0.0)
    mae_atr: Mapped[float] = mapped_column(Float, default=0.0)
    resolved_time: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    __table_args__ = (
        Index("ix_sig_unique", "provider", "symbol", "timeframe", "entry_time", "side", unique=True),
    )


class MarketStorage:
    """Async SQL (SQLite/PostgreSQL) persistence + optional Redis/in-memory cache."""

    def __init__(self, database_url: str, redis_url: Optional[str] = None) -> None:
        self.database_url = database_url
        self.redis_url = redis_url
        self.engine: Optional[AsyncEngine] = None
        self.session_factory: Optional[async_sessionmaker[AsyncSession]] = None
        self._redis = None
        self._mem_cache: Dict[str, str] = {}

    async def init(self) -> None:
        if self.database_url.startswith("sqlite"):
            os.makedirs("./data", exist_ok=True)
        self.engine = create_async_engine(self.database_url, echo=False, future=True)
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        if self.redis_url:
            try:
                import redis.asyncio as aioredis

