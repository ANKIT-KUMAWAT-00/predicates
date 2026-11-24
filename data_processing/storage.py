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

                client = aioredis.from_url(self.redis_url, decode_responses=True)
                await client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
        if self.engine is not None:
            await self.engine.dispose()

    async def upsert_candles(self, candles: List[Candle]) -> None:
        if not candles or not self.session_factory:
            return
        rows = [
            {
                "provider": c.provider,
                "symbol": c.symbol,
                "timeframe": c.timeframe.value,
                "time": c.time,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
                "tick_count": c.tick_count,
                "is_closed": c.is_closed,
            }
            for c in candles
        ]
        async with self.session_factory() as session:
            if self.database_url.startswith("sqlite"):
                stmt = sqlite_insert(CandleRow).values(rows)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["provider", "symbol", "timeframe", "time"],
                    set_={
                        "open": stmt.excluded.open,
                        "high": stmt.excluded.high,
                        "low": stmt.excluded.low,
                        "close": stmt.excluded.close,
                        "volume": stmt.excluded.volume,
                        "tick_count": stmt.excluded.tick_count,
                        "is_closed": stmt.excluded.is_closed,
                    },
                )
                await session.execute(stmt)
            else:
                from sqlalchemy.dialects.postgresql import insert as pg_insert

                stmt = pg_insert(CandleRow).values(rows)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["provider", "symbol", "timeframe", "time"],
                    set_={
                        "open": stmt.excluded.open,
                        "high": stmt.excluded.high,
                        "low": stmt.excluded.low,
                        "close": stmt.excluded.close,
                        "volume": stmt.excluded.volume,
                        "tick_count": stmt.excluded.tick_count,
                        "is_closed": stmt.excluded.is_closed,
                    },
                )
                await session.execute(stmt)
            await session.commit()

    async def load_candles(
        self,
        provider: str,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 1000,
    ) -> List[Candle]:
        if not self.session_factory:
            return []
        async with self.session_factory() as session:
            stmt = (
                select(CandleRow)
                .where(
                    CandleRow.provider == provider,
                    CandleRow.symbol == symbol,
                    CandleRow.timeframe == timeframe.value,
                )
                .order_by(CandleRow.time.desc())
                .limit(limit)
            )
            res = await session.execute(stmt)
            rows = list(reversed(res.scalars().all()))
            return [
                Candle(
                    time=r.time,
                    open=r.open,
                    high=r.high,
                    low=r.low,
                    close=r.close,
                    volume=r.volume,
                    tick_count=r.tick_count,
                    is_closed=r.is_closed,
                    provider=r.provider,
                    symbol=r.symbol,
                    timeframe=Timeframe(r.timeframe),
                )
                for r in rows
            ]

    async def cache_set(self, key: str, payload: dict, ttl_sec: int = 60) -> None:
        raw = json.dumps(payload)
        if self._redis is not None:
            try:
                await self._redis.set(key, raw, ex=ttl_sec)
                return
            except Exception:
                pass
        self._mem_cache[key] = raw

    async def cache_get(self, key: str) -> Optional[dict]:
        if self._redis is not None:
            try:
                val = await self._redis.get(key)
                if val:
                    return json.loads(val)
            except Exception:
                pass
        raw = self._mem_cache.get(key)
        return json.loads(raw) if raw else None

    async def record_signal_prediction(
        self,
        provider: str,
        symbol: str,
        timeframe: str,
        side: str,
        entry_time: int,
        entry_price: float,
        sl: float,
        tp: float,
        atr: float,
        features: List[float],
    ) -> None:
        if not self.session_factory:
            return
        async with self.session_factory() as session:
            existing = await session.execute(
                select(SignalOutcomeRow).where(
                    SignalOutcomeRow.provider == provider,
                    SignalOutcomeRow.symbol == symbol,
                    SignalOutcomeRow.timeframe == timeframe,
                    SignalOutcomeRow.entry_time == entry_time,
                    SignalOutcomeRow.side == side,
                )
            )
            if existing.scalar_one_or_none() is not None:
                return
            session.add(
                SignalOutcomeRow(
                    provider=provider,
                    symbol=symbol,
                    timeframe=timeframe,
                    side=side,
                    entry_time=entry_time,
                    entry_price=entry_price,
                    sl=sl,
                    tp=tp,
                    atr=atr,
                    features_json=json.dumps([round(float(x), 4) for x in features]),
                    status="PENDING",
                )
            )
            await session.commit()

    async def load_signals(
        self,
        provider: str,
        symbol: str,
        timeframe: str,
        status: Optional[str] = None,
        limit: int = 200,
    ) -> List[SignalOutcomeRow]:
        if not self.session_factory:
            return []
        async with self.session_factory() as session:
            stmt = select(SignalOutcomeRow).where(
                SignalOutcomeRow.provider == provider,
                SignalOutcomeRow.symbol == symbol,
                SignalOutcomeRow.timeframe == timeframe,
            )
            if status:
                stmt = stmt.where(SignalOutcomeRow.status == status)
            stmt = stmt.order_by(SignalOutcomeRow.entry_time.desc()).limit(limit)
            res = await session.execute(stmt)
            return list(reversed(res.scalars().all()))

    async def resolve_signal(
        self,
        signal_id: int,
        status: str,
        mfe_atr: float,
        mae_atr: float,
        resolved_time: int,
    ) -> None:
        if not self.session_factory:
            return
        async with self.session_factory() as session:
            row = await session.get(SignalOutcomeRow, signal_id)
            if row is not None:
                row.status = status
                row.mfe_atr = round(float(mfe_atr), 3)
                row.mae_atr = round(float(mae_atr), 3)
                row.resolved_time = resolved_time
                await session.commit()
