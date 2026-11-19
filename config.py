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

    mt5_login: Optional[int] = None
    mt5_password: Optional[str] = None
    mt5_server: Optional[str] = None
    mt5_path: Optional[str] = None
    mt5_bridge_url: Optional[str] = None

    oanda_api_key: Optional[str] = None
    oanda_account_id: Optional[str] = None
    oanda_environment: str = "practice"

    twelvedata_api_key: Optional[str] = None
    fred_api_key: Optional[str] = None
    finnhub_api_key: Optional[str] = None

    database_url: str = "sqlite+aiosqlite:///./data/market.db"
    redis_url: Optional[str] = None

    tick_poll_interval_ms: int = 800
    stale_tick_threshold_sec: int = 15
    disconnected_threshold_sec: int = 45

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def symbol_candidates(self) -> List[str]:
        return [s.strip() for s in self.mt5_symbol_candidates.split(",") if s.strip()]

    @property
    def cors_origin_list(self) -> List[str]:
        return [s.strip() for s in self.cors_origins.split(",") if s.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
