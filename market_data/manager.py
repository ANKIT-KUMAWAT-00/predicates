from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from config import Settings
from data_processing.processor import apply_tick_to_candles, sanitize_and_deduplicate
from data_processing.storage import MarketStorage
from market_data.base import MarketDataProvider
from market_data.binance_paxg_provider import BinancePAXGProvider
from market_data.kraken_paxg_provider import KrakenPAXGProvider
from market_data.models import (
    Candle,
    ConnectionState,
    DataQualityReport,
    ProviderInfo,
    ProviderRuntimeStatus,
    QuoteTick,
    Timeframe,
)
from market_data.mt5_provider import MT5Provider
from market_data.oanda_provider import OandaProvider
from market_data.swissquote_provider import SwissquoteLiveProvider
from market_data.twelvedata_provider import TwelveDataProvider
from market_data.yahoo_futures_provider import YahooFuturesProvider

logger = logging.getLogger(__name__)


class MarketDataManager:
    """
    Coordinates live market data providers, maintains timeframe candle buffers,
    persists live ticks into OHLCV bars, handles reconnect backoff, and broadcasts
    live updates to connected WebSocket subscribers.
    """

    def __init__(self, settings: Settings, storage: MarketStorage) -> None:
        self.settings = settings
        self.storage = storage

        self.swissquote = SwissquoteLiveProvider(settings, storage)
        self.providers: Dict[str, MarketDataProvider] = {
            "mt5": MT5Provider(settings),
            "oanda": OandaProvider(settings),
            "twelvedata": TwelveDataProvider(settings),
            "swissquote": self.swissquote,
            "kraken_paxg": KrakenPAXGProvider(),
            "binance_paxg": BinancePAXGProvider(),
            "yahoo_gcf": YahooFuturesProvider(),
        }
        self.provider_infos: Dict[str, ProviderInfo] = {}

        self.active_provider_id: str = "swissquote"
        self.active_symbol: str = "XAU/USD"
        self.last_quote: Optional[QuoteTick] = None
        self.spot_reference_quote: Optional[QuoteTick] = None
        self.last_update_ms: Optional[int] = None
        self.last_error: Optional[str] = None

        # Candle cache keyed by (provider_id, symbol, timeframe)
        self._candles: Dict[Tuple[str, str, Timeframe], List[Candle]] = {}
        self._quality: Dict[Tuple[str, str, Timeframe], DataQualityReport] = {}
        self._historical_loaded: Set[Tuple[str, str, Timeframe]] = set()
        self._subscribers: Set[asyncio.Queue[Dict[str, Any]]] = set()

        self._poll_task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        await self.refresh_providers()
        await self._select_initial_provider()
        self._stop_event.clear()
        self._poll_task = asyncio.create_task(self._live_loop(), name="market-data-live-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        for p in self.providers.values():
            close_fn = getattr(p, "close", None)
            if close_fn:
                await close_fn()

    async def refresh_providers(self) -> List[ProviderInfo]:
        checks = await asyncio.gather(
            *(p.check_availability() for p in self.providers.values()),
            return_exceptions=True,
        )
        infos: List[ProviderInfo] = []
        for pid, res in zip(self.providers.keys(), checks):
            if isinstance(res, Exception):
                info = ProviderInfo(
                    id=pid,
                    name=self.providers[pid].provider_name,
                    category="unknown",
                    is_available=False,
                    is_spot_xauusd=False,
                    supports_historical=False,
                    supports_live_ticks=False,
                    default_symbol=self.providers[pid].default_symbol,
                    limitations="Availability check failed.",
                    unavailable_reason=str(res),
                )
            else:
                info = res
            self.provider_infos[pid] = info
            infos.append(info)
        return infos

    async def _select_initial_provider(self) -> None:
        pref = self.settings.market_data_provider.lower()
        if pref != "auto" and pref in self.providers:
            info = self.provider_infos.get(pref)
            if info and info.is_available:
                self.active_provider_id = pref
                self.active_symbol = info.default_symbol
                return

        # Auto priority: MT5 -> OANDA -> TwelveData -> Kraken/Binance (if historical needed) or Swissquote
        for pid in ("mt5", "oanda", "twelvedata"):
            info = self.provider_infos.get(pid)
            if info and info.is_available:
                self.active_provider_id = pid
                self.active_symbol = info.default_symbol
                return

        # Prefer Swissquote true Spot XAU/USD once >= 120 persisted 1m Spot candles exist
        sq_info = self.provider_infos.get("swissquote")
        if sq_info and sq_info.is_available:
            stored_sq_1m = await self.storage.load_candles("swissquote", sq_info.default_symbol, Timeframe.M1, limit=120)
            if len(stored_sq_1m) >= 120:
                self.active_provider_id = "swissquote"
                self.active_symbol = sq_info.default_symbol
                return

        # For rich immediate historical candlestick chart out-of-the-box without MT5/keys,
        # prefer 24/7 Kraken PAXG/USD (or Binance PAXGUSDT or Yahoo GC=F), while keeping Swissquote Spot XAU/USD live reference!
        for pid in ("kraken_paxg", "binance_paxg", "yahoo_gcf", "swissquote"):
            info = self.provider_infos.get(pid)
            if info and info.is_available:
                self.active_provider_id = pid
                self.active_symbol = info.default_symbol
                return

    async def switch_provider(self, provider_id: str, symbol: Optional[str] = None) -> ProviderRuntimeStatus:
        if provider_id not in self.providers:
            raise ValueError(f"Unknown provider: {provider_id}")
        info = await self.providers[provider_id].check_availability()
        self.provider_infos[provider_id] = info
        if not info.is_available:
            raise RuntimeError(info.unavailable_reason or f"Provider {provider_id} is unavailable.")

        async with self._lock:
            self.active_provider_id = provider_id
            self.active_symbol = symbol.strip() if symbol and symbol.strip() else info.default_symbol
            self.last_quote = None
            self.last_error = None
        return self.get_status()

    async def get_candles(
        self,
        timeframe: Timeframe,
        limit: int = 500,
        provider_id: Optional[str] = None,
        symbol: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Tuple[List[Candle], DataQualityReport]:
        pid = provider_id or self.active_provider_id
        provider = self.providers[pid]
        sym = symbol or (self.active_symbol if pid == self.active_provider_id else provider.default_symbol)
        key = (pid, sym, timeframe)

        if not force_refresh and key in self._historical_loaded and key in self._candles:
            cached = self._candles[key][-limit:]
            return cached, self._quality[key]

        raw = await provider.fetch_historical_candles(sym, timeframe, limit=limit)
        # Merge locally stored candles + any live-buffered forming candles
        stored = await self.storage.load_candles(pid, sym, timeframe, limit=limit)
        live_buf = self._candles.get(key, [])
        combined = stored + raw + live_buf
        cleaned, report = sanitize_and_deduplicate(combined, timeframe)

        if cleaned:
            await self.storage.upsert_candles(cleaned[-limit:])

        async with self._lock:
            self._candles[key] = cleaned
            self._quality[key] = report
            self._historical_loaded.add(key)
        return cleaned[-limit:], report

    def subscribe(self) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[Dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def _broadcast(self, message: Dict[str, Any]) -> None:
        dead: List[asyncio.Queue[Dict[str, Any]]] = []
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(message)
            except Exception:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    def get_connection_state(self) -> Tuple[ConnectionState, Optional[float]]:
        if self.last_update_ms is None:
            return ConnectionState.DISCONNECTED, None
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        age_sec = max(0.0, (now_ms - self.last_update_ms) / 1000.0)
        if age_sec <= self.settings.stale_tick_threshold_sec:
            return ConnectionState.LIVE, round(age_sec, 2)
        if age_sec <= self.settings.disconnected_threshold_sec:
            return ConnectionState.DELAYED, round(age_sec, 2)
        return ConnectionState.DISCONNECTED, round(age_sec, 2)

    def get_status(self) -> ProviderRuntimeStatus:
        state, age = self.get_connection_state()
        info = self.provider_infos.get(self.active_provider_id)
        last_iso = (
            datetime.fromtimestamp(self.last_update_ms / 1000.0, tz=timezone.utc).isoformat()
            if self.last_update_ms
            else None
        )
        return ProviderRuntimeStatus(
            active_provider=self.active_provider_id,
            active_provider_name=info.name if info else self.active_provider_id,
            symbol=self.active_symbol,
            connection_state=state,
            last_update_ms=self.last_update_ms,
            last_update_iso=last_iso,
            age_seconds=age,
            error_message=self.last_error,
            limitations=info.limitations if info else "",
            is_spot_xauusd=info.is_spot_xauusd if info else False,
            available_providers=list(self.provider_infos.values()),
            spot_reference_quote=self.spot_reference_quote,
        )

    async def _live_loop(self) -> None:
        backoff_sec = self.settings.tick_poll_interval_ms / 1000.0
        max_backoff = 15.0
        persist_counter = 0

        while not self._stop_event.is_set():
            try:
                pid = self.active_provider_id
                sym = self.active_symbol
                provider = self.providers[pid]

                # Fetch active provider live quote AND always keep Swissquote Spot XAU/USD reference fresh
                if pid == "swissquote":
                    tick = await provider.fetch_latest_quote(sym)
                    sq_tick = tick
                else:
                    tick, sq_res = await asyncio.gather(
                        provider.fetch_latest_quote(sym),
                        self.swissquote.fetch_latest_quote("XAU/USD"),
                        return_exceptions=True,
                    )
                    sq_tick = None if isinstance(sq_res, Exception) else sq_res

                if isinstance(sq_tick, QuoteTick):
                    self.spot_reference_quote = sq_tick
                    # Always record Swissquote Spot XAU/USD ticks into 1m-1h candles in the background!
                    await self._ingest_tick_to_buffers("swissquote", "XAU/USD", sq_tick, persist=(persist_counter % 5 == 0))

                if tick is not None:
                    self.last_quote = tick
                    self.last_update_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                    self.last_error = None
                    backoff_sec = self.settings.tick_poll_interval_ms / 1000.0

                    updated_bars = await self._ingest_tick_to_buffers(
                        pid, sym, tick, persist=(persist_counter % 5 == 0)
                    )
                    await self._broadcast(
                        {
                            "type": "market_update",
                            "quote": tick.model_dump(),
                            "spot_reference": self.spot_reference_quote.model_dump()
                            if self.spot_reference_quote
                            else None,
                            "candles": {tf.value: c.model_dump() for tf, c in updated_bars.items()},
                            "status": self.get_status().model_dump(),
                        }
                    )
                persist_counter += 1
                await asyncio.sleep(backoff_sec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("Live market poll error (%s): %s", self.active_provider_id, exc)
                await self._broadcast(
                    {
                        "type": "status_update",
                        "status": self.get_status().model_dump(),
                    }
                )
                backoff_sec = min(max_backoff, max(1.5, backoff_sec * 1.5))
                await asyncio.sleep(backoff_sec)

    async def _ingest_tick_to_buffers(
        self,
        provider_id: str,
        symbol: str,
        tick: QuoteTick,
        persist: bool = False,
    ) -> Dict[Timeframe, Candle]:
        updated: Dict[Timeframe, Candle] = {}
        to_persist: List[Candle] = []

        async with self._lock:
            for tf in Timeframe:
                key = (provider_id, symbol, tf)
                buf = self._candles.get(key)
                if buf is None:
                    buf = await self.storage.load_candles(provider_id, symbol, tf, limit=500)
                buf, bar = apply_tick_to_candles(buf, tick, tf)
                if len(buf) > 2500:
                    buf = buf[-2500:]
                self._candles[key] = buf
                if key not in self._quality:
                    self._quality[key] = DataQualityReport(
                        total_candles=len(buf),
                        duplicates_removed=0,
                        invalid_candles_dropped=0,
                        missing_intervals=0,
                        first_timestamp=buf[0].time if buf else None,
                        last_timestamp=buf[-1].time if buf else None,
                    )
                updated[tf] = bar
                if persist:
                    to_persist.extend(buf[-2:])

        if to_persist:
            await self.storage.upsert_candles(to_persist)
        return updated
