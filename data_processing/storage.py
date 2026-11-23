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


