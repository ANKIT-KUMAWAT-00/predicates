from __future__ import annotations

from functools import lru_cache
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    market_data_provider: str = "auto"
    xauusd_symbol: str = "XAUUSD"
    mt5_symbol_candidates: str = "XAUUSD,GOLD,XAUUSDm,XAUUSD.pro,XAUUSD.a,XAU/USD"
    swissquote_instrument: str = "XAU/USD"

