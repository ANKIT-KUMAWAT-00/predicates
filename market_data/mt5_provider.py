from __future__ import annotations

import platform
from datetime import datetime, timezone
from typing import List, Optional

import httpx

from config import Settings
from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class MT5Provider(MarketDataProvider):
    """
    MetaTrader 5 provider supporting:
    1) Native MetaTrader5 Python package (Windows with running MT5 terminal)
    2) Remote MT5_BRIDGE_URL HTTP gateway (for macOS/Linux Docker deployments)
    Supports broker-specific symbol names (XAUUSD, GOLD, XAUUSDm, XAUUSD.pro, etc.).
    """

    provider_id = "mt5"
    provider_name = "MetaTrader 5 (Broker)"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._mt5 = None
        self._resolved_symbol: Optional[str] = None

    @property
    def default_symbol(self) -> str:
        return self._resolved_symbol or self.settings.xauusd_symbol

    def _try_import_native(self):
        if self._mt5 is not None:
            return self._mt5
        try:
            import MetaTrader5 as mt5  # type: ignore

            self._mt5 = mt5
            return mt5
        except ImportError:
            return None

    async def check_availability(self) -> ProviderInfo:
        candidates = self.settings.symbol_candidates
        if self.settings.mt5_bridge_url:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(f"{self.settings.mt5_bridge_url.rstrip('/')}/health")
                    if resp.status_code == 200:
                        data = resp.json()
                        sym = data.get("symbol") or self.settings.xauusd_symbol
                        self._resolved_symbol = sym
                        return ProviderInfo(
                            id=self.provider_id,
                            name=self.provider_name,
                            category="broker",
                            is_available=True,
                            is_spot_xauusd=True,
                            supports_historical=True,
                            supports_live_ticks=True,
                            default_symbol=sym,
                            supported_symbols=candidates,
                            limitations="Connected via MT5_BRIDGE_URL.",
                        )
            except Exception as exc:
                return ProviderInfo(
                    id=self.provider_id,
                    name=self.provider_name,
                    category="broker",
                    is_available=False,
                    is_spot_xauusd=True,
                    supports_historical=True,
                    supports_live_ticks=True,
                    default_symbol=self.settings.xauusd_symbol,
                    supported_symbols=candidates,
                    limitations="Requires Windows MT5 terminal or MT5_BRIDGE_URL HTTP gateway.",
                    unavailable_reason=f"MT5 bridge unreachable: {exc}",
                )

        mt5 = self._try_import_native()
        if mt5 is None:
            sys_name = platform.system()
            reason = (
                f"MetaTrader5 Python package is not installed (native MT5 wheels are Windows-only; detected {sys_name}). "
                "Set MT5_BRIDGE_URL to connect to a Windows/Wine MT5 bridge."
            )
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="broker",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol=self.settings.xauusd_symbol,
                supported_symbols=candidates,
                limitations="Official MetaTrader5 package requires Windows; macOS/Linux requires MT5_BRIDGE_URL.",
                unavailable_reason=reason,
            )

        init_kwargs = {}
        if self.settings.mt5_path:
            init_kwargs["path"] = self.settings.mt5_path
        if self.settings.mt5_login and self.settings.mt5_password and self.settings.mt5_server:
            init_kwargs.update(
                login=self.settings.mt5_login,
                password=self.settings.mt5_password,
                server=self.settings.mt5_server,
            )

        if not mt5.initialize(**init_kwargs):
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="broker",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol=self.settings.xauusd_symbol,
                supported_symbols=candidates,
                limitations="Requires active MetaTrader 5 terminal.",
                unavailable_reason=f"MT5 initialize failed: {mt5.last_error()}",
            )

        matched = self._find_native_symbol(mt5, [self.settings.xauusd_symbol] + candidates)
        if not matched:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="broker",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol=self.settings.xauusd_symbol,
                supported_symbols=candidates,
                limitations="Broker symbol must exist in Market Watch.",
                unavailable_reason=f"None of {candidates} found in MT5 Market Watch.",
            )

        self._resolved_symbol = matched
        return ProviderInfo(
            id=self.provider_id,
            name=self.provider_name,
            category="broker",
            is_available=True,
            is_spot_xauusd=True,
            supports_historical=True,
            supports_live_ticks=True,
            default_symbol=matched,
            supported_symbols=candidates,
            limitations="Connected to local MetaTrader 5 terminal.",
        )

    @staticmethod
    def _find_native_symbol(mt5, candidates: List[str]) -> Optional[str]:
        for sym in candidates:
            info = mt5.symbol_info(sym)
            if info is not None:
                mt5.symbol_select(sym, True)
                return sym
        all_syms = mt5.symbols_get() or []
        for s in all_syms:
            upper = s.name.upper()
            if "XAUUSD" in upper or upper == "GOLD" or upper.startswith("GOLD."):
                mt5.symbol_select(s.name, True)
                return s.name
        return None

    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        sym = self.resolve_symbol(symbol)
        if self.settings.mt5_bridge_url:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    f"{self.settings.mt5_bridge_url.rstrip('/')}/candles",
                    params={"symbol": sym, "timeframe": timeframe.value, "limit": limit},
                )
                resp.raise_for_status()
                items = resp.json()
                return [
                    Candle(
                        time=int(row["time"]),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("tick_volume", row.get("volume", 0))),
                        tick_count=int(row.get("tick_volume", 1)),
                        is_closed=True,
                        provider=self.provider_id,
                        symbol=sym,
                        timeframe=timeframe,
                    )
                    for row in items
                ]

        mt5 = self._try_import_native()
        if mt5 is None:
            raise RuntimeError("MetaTrader5 is unavailable on this platform.")

        tf_map = {
            Timeframe.M1: mt5.TIMEFRAME_M1,
            Timeframe.M5: mt5.TIMEFRAME_M5,
            Timeframe.M15: mt5.TIMEFRAME_M15,
            Timeframe.M30: mt5.TIMEFRAME_M30,
            Timeframe.H1: mt5.TIMEFRAME_H1,
        }
        rates = mt5.copy_rates_from_pos(sym, tf_map[timeframe], 0, limit)
        if rates is None:
            raise RuntimeError(f"MT5 copy_rates_from_pos failed: {mt5.last_error()}")

        candles: List[Candle] = []
        for i, r in enumerate(rates):
            candles.append(
                Candle(
                    time=int(r["time"]),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    volume=float(r["tick_volume"]),
                    tick_count=int(r["tick_volume"]),
                    is_closed=i < len(rates) - 1,
                    provider=self.provider_id,
                    symbol=sym,
                    timeframe=timeframe,
                )
            )
        return candles

    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        sym = self.resolve_symbol(symbol)
        if self.settings.mt5_bridge_url:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{self.settings.mt5_bridge_url.rstrip('/')}/tick",
                    params={"symbol": sym},
                )
                resp.raise_for_status()
                d = resp.json()
                return QuoteTick.from_bid_ask(
                    provider=self.provider_id,
                    symbol=sym,
                    bid=float(d["bid"]),
                    ask=float(d["ask"]),
                    timestamp_ms=int(d.get("time_msc") or datetime.now(timezone.utc).timestamp() * 1000),
                    volume=float(d.get("volume", 1.0)),
                )

        mt5 = self._try_import_native()
        if mt5 is None:
            return None
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            return None
        return QuoteTick.from_bid_ask(
            provider=self.provider_id,
            symbol=sym,
            bid=float(tick.bid),
            ask=float(tick.ask),
            timestamp_ms=int(tick.time_msc),
            volume=float(getattr(tick, "volume", 1.0) or 1.0),
        )
