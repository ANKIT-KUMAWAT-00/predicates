from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

from config import Settings
from fundamental_analysis.news_scraper import NewsIntelligenceOutput, fetch_live_gold_news
from fundamental_analysis.speeches import USSpeechesOutput, fetch_us_speeches

IST = ZoneInfo("Asia/Kolkata")

GOLD_MACRO_KEYWORDS = (
    "cpi",
    "nonfarm",
    "non-farm",
    "nfp",
    "fomc",
    "fed",
    "federal funds",
    "pce",
    "unemployment",
    "jobless",
    "gdp",
    "ppi",
    "powell",
    "warsh",
    "speaks",
    "speech",
    "remarks",
    "testifies",
    "press conference",
    "treasury",
    "retail sales",
    "ism",
)


class MacroMetric(BaseModel):
    symbol: str
    name: str
    value: Optional[float] = None
    change_pct: Optional[float] = None
    unit: str = ""
    gold_bias: Literal["BULLISH_FOR_GOLD", "BEARISH_FOR_GOLD", "NEUTRAL", "UNAVAILABLE"] = "UNAVAILABLE"
    status: Literal["VERIFIED", "UNAVAILABLE"] = "UNAVAILABLE"
    last_update_ist: Optional[str] = None
    note: str = ""


class EconomicEvent(BaseModel):
    title: str
    country: str
    impact: str
    release_time_utc: str
    release_time_ist: str
    is_upcoming: bool
    previous: str = ""
    forecast: str = ""
    actual: str = ""
    expected_gold_impact: Literal[
        "BULLISH_POTENTIAL",
        "BEARISH_POTENTIAL",
        "VOLATILITY_RISK",
        "NEUTRAL",
    ] = "VOLATILITY_RISK"
    actual_reaction_note: str = ""
    data_status: Literal["VERIFIED", "ESTIMATED", "UNAVAILABLE"] = "VERIFIED"


class FedHeadline(BaseModel):
    title: str
    published_ist: str
    link: str


class FundamentalAnalysisOutput(BaseModel):
    dxy: MacroMetric
    us10y_nominal: MacroMetric
    us10y_real_yield: MacroMetric
    macro_bias_for_gold: Literal["BULLISH", "BEARISH", "MIXED", "UNAVAILABLE"] = "UNAVAILABLE"
    high_impact_news_within_60m: bool = False
    upcoming_events: List[EconomicEvent] = Field(default_factory=list)
    fed_announcements: List[FedHeadline] = Field(default_factory=list)
    news: Optional[NewsIntelligenceOutput] = None
    speeches: Optional[USSpeechesOutput] = None
    last_refresh_ist: str
    limitations: str = ""


def _to_ist_str(dt: datetime) -> str:
    return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")


async def _fetch_yahoo_metric(
    client: httpx.AsyncClient,
    symbol: str,
    name: str,
    unit: str,
    inverse_for_gold: bool = True,
) -> MacroMetric:
    try:
        resp = await client.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"interval": "15m", "range": "5d"},
        )
        resp.raise_for_status()
        results = resp.json().get("chart", {}).get("result") or []
        if not results:
            raise RuntimeError("Empty Yahoo chart response")
        res = results[0]
        meta = res.get("meta", {})
        price = float(meta.get("regularMarketPrice") or 0)
        prev_close = float(meta.get("chartPreviousClose") or price)
        mkt_ts = int(meta.get("regularMarketTime") or datetime.now(timezone.utc).timestamp())
        chg_pct = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        if abs(chg_pct) < 0.08:
            bias: Literal["BULLISH_FOR_GOLD", "BEARISH_FOR_GOLD", "NEUTRAL", "UNAVAILABLE"] = "NEUTRAL"
        elif inverse_for_gold:
            bias = "BEARISH_FOR_GOLD" if chg_pct > 0 else "BULLISH_FOR_GOLD"
        else:
            bias = "BULLISH_FOR_GOLD" if chg_pct > 0 else "BEARISH_FOR_GOLD"

        return MacroMetric(
            symbol=symbol,
            name=name,
            value=round(price, 3),
            change_pct=round(chg_pct, 3),
            unit=unit,
            gold_bias=bias,
            status="VERIFIED",
            last_update_ist=_to_ist_str(datetime.fromtimestamp(mkt_ts, tz=timezone.utc)),
            note="Verified live quote via Yahoo Finance.",
        )
    except Exception as exc:
        return MacroMetric(
            symbol=symbol,
            name=name,
            unit=unit,
            gold_bias="UNAVAILABLE",
            status="UNAVAILABLE",
            note=f"Unavailable: {exc}",
        )


async def _fetch_real_yield(client: httpx.AsyncClient, settings: Settings) -> MacroMetric:
    """Fetch 10Y TIPS Real Yield from FRED (requires working FRED CSV or FRED_API_KEY)."""
    if settings.fred_api_key:
        try:
            resp = await client.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": "DFII10",
                    "api_key": settings.fred_api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": 5,
                },
            )
            resp.raise_for_status()
            for obs in resp.json().get("observations", []):
                val = obs.get("value", ".")
                if val != ".":
                    num = float(val)
                    return MacroMetric(
                        symbol="DFII10",
                        name="US 10Y Real Yield (TIPS)",
                        value=round(num, 3),
                        unit="%",
                        gold_bias="BEARISH_FOR_GOLD" if num > 1.8 else "NEUTRAL",
                        status="VERIFIED",
                        last_update_ist=obs.get("date"),
                        note="Verified daily FRED DFII10 observation.",
                    )
        except Exception as exc:
            return MacroMetric(
                symbol="DFII10",
                name="US 10Y Real Yield (TIPS)",
                unit="%",
                status="UNAVAILABLE",
                note=f"FRED API error: {exc}",
            )

    try:
        resp = await client.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10")
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip() and not ln.startswith("DATE")]
        for ln in reversed(lines):
            dt_str, val_str = ln.split(",", 1)
            if val_str != ".":
                num = float(val_str)
                return MacroMetric(
                    symbol="DFII10",
                    name="US 10Y Real Yield (TIPS)",
                    value=round(num, 3),
                    unit="%",
                    gold_bias="BEARISH_FOR_GOLD" if num > 1.8 else "NEUTRAL",
                    status="VERIFIED",
                    last_update_ist=dt_str,
                    note="Verified FRED DFII10 CSV observation.",
                )
    except Exception as exc:
        return MacroMetric(
            symbol="DFII10",
            name="US 10Y Real Yield (TIPS)",
            unit="%",
            status="UNAVAILABLE",
            note=f"Real yield unavailable ({exc}). Set FRED_API_KEY in .env for reliable FRED access.",
        )

    return MacroMetric(
        symbol="DFII10",
        name="US 10Y Real Yield (TIPS)",
        unit="%",
        status="UNAVAILABLE",
        note="No valid DFII10 observations returned.",
    )


_CALENDAR_CACHE: List[EconomicEvent] = []
_CALENDAR_LAST_FETCH_TS: float = 0.0
_CALENDAR_COOLDOWN_UNTIL: float = 0.0


async def _fetch_calendar(client: httpx.AsyncClient) -> tuple[List[EconomicEvent], bool, str]:
    global _CALENDAR_CACHE, _CALENDAR_LAST_FETCH_TS, _CALENDAR_COOLDOWN_UNTIL
    now_utc = datetime.now(timezone.utc)
    now_ts = now_utc.timestamp()

    # Respect 10-minute cache/cooldown to avoid HTTP 429 from faireconomy.media
    if _CALENDAR_CACHE and (now_ts - _CALENDAR_LAST_FETCH_TS) < 600.0:
        near = any(
            ev.impact == "High" and -900 <= (datetime.fromisoformat(ev.release_time_utc).timestamp() - now_ts) <= 3600
            for ev in _CALENDAR_CACHE
        )
        return _CALENDAR_CACHE, near, ""
    if now_ts < _CALENDAR_COOLDOWN_UNTIL:
        near = any(
            ev.impact == "High" and -900 <= (datetime.fromisoformat(ev.release_time_utc).timestamp() - now_ts) <= 3600
            for ev in _CALENDAR_CACHE
        )
        return _CALENDAR_CACHE, near, "Calendar feed rate-limited; using cooldown cache."

    events: List[EconomicEvent] = []
    near_high_impact = False

    try:
        resp = await client.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json")
        if resp.status_code == 429:
            _CALENDAR_COOLDOWN_UNTIL = now_ts + 600.0
            return _CALENDAR_CACHE, False, "Economic calendar rate-limited (429); retrying in 10m."
        resp.raise_for_status()
        raw = resp.json()
        if not isinstance(raw, list):
            return _CALENDAR_CACHE, False, "Unexpected economic calendar payload."

        for item in raw:
            country = str(item.get("country") or "").upper()
            title = str(item.get("title") or "")
            impact = str(item.get("impact") or "Low")
            if country != "USD":
                continue

            is_gold_key = any(kw in title.lower() for kw in GOLD_MACRO_KEYWORDS)
            if impact not in {"High", "Medium"} and not is_gold_key:
                continue

            date_raw = str(item.get("date") or "")
            try:
                dt = datetime.fromisoformat(date_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            except Exception:
                continue

            diff_min = (dt - now_utc).total_seconds() / 60.0
            is_upcoming = diff_min >= -15.0
            if impact == "High" and -15.0 <= diff_min <= 60.0:
                near_high_impact = True

            actual = str(item.get("actual") or "")
            forecast = str(item.get("forecast") or "")
            previous = str(item.get("previous") or "")

            expected_impact: Literal[
                "BULLISH_POTENTIAL", "BEARISH_POTENTIAL", "VOLATILITY_RISK", "NEUTRAL"
            ] = "VOLATILITY_RISK" if impact == "High" else "NEUTRAL"
            reaction_note = "Pending release."
            if actual:
                reaction_note = f"Released actual={actual} vs forecast={forecast or 'N/A'} (prev={previous or 'N/A'})."

            events.append(
                EconomicEvent(
                    title=title,
                    country=country,
                    impact=impact,
                    release_time_utc=dt.astimezone(timezone.utc).isoformat(),
                    release_time_ist=_to_ist_str(dt),
                    is_upcoming=is_upcoming,
                    previous=previous,
                    forecast=forecast,
                    actual=actual,
                    expected_gold_impact=expected_impact,
                    actual_reaction_note=reaction_note,
                    data_status="VERIFIED",
                )
            )

        events.sort(key=lambda e: e.release_time_utc)
        _CALENDAR_CACHE = events[:20]
        _CALENDAR_LAST_FETCH_TS = now_ts
        return _CALENDAR_CACHE, near_high_impact, ""
    except Exception as exc:
        _CALENDAR_COOLDOWN_UNTIL = now_ts + 300.0
        return _CALENDAR_CACHE, False, f"Economic calendar unavailable ({exc})."


async def _fetch_fed_rss(client: httpx.AsyncClient) -> List[FedHeadline]:
    try:
        resp = await client.get("https://www.federalreserve.gov/feeds/press_monetary.xml")
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        headlines: List[FedHeadline] = []
        for item in root.findall("./channel/item")[:5]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            link = (item.findtext("link") or "").strip()
            if title:
                headlines.append(FedHeadline(title=title, published_ist=pub, link=link))
        return headlines
    except Exception:
        return []


async def fetch_fundamentals(settings: Settings) -> FundamentalAnalysisOutput:
    now_ist = _to_ist_str(datetime.now(timezone.utc))
    async with httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
        dxy = await _fetch_yahoo_metric(client, "DX-Y.NYB", "US Dollar Index (DXY)", "pts", inverse_for_gold=True)
        us10y = await _fetch_yahoo_metric(client, "^TNX", "US 10Y Treasury Yield", "%", inverse_for_gold=True)
        real_yield = await _fetch_real_yield(client, settings)
        events, near_news, cal_err = await _fetch_calendar(client)
        fed = await _fetch_fed_rss(client)
    news = await fetch_live_gold_news(force=False)
    speeches = await fetch_us_speeches(force=False)

    biases = [m.gold_bias for m in (dxy, us10y) if m.status == "VERIFIED"]
    if news.sentiment in {"BULLISH", "BEARISH"} and abs(news.sentiment_score) >= 0.20:
        biases.append("BULLISH_FOR_GOLD" if news.sentiment == "BULLISH" else "BEARISH_FOR_GOLD")
    if speeches.overall_tone == "HAWKISH" and speeches.tone_score <= -0.25:
        biases.append("BEARISH_FOR_GOLD")
    elif speeches.overall_tone == "DOVISH" and speeches.tone_score >= 0.25:
        biases.append("BULLISH_FOR_GOLD")
    if not biases:
        macro_bias: Literal["BULLISH", "BEARISH", "MIXED", "UNAVAILABLE"] = "UNAVAILABLE"
    elif all(b == "BULLISH_FOR_GOLD" for b in biases):
        macro_bias = "BULLISH"
    elif all(b == "BEARISH_FOR_GOLD" for b in biases):
        macro_bias = "BEARISH"
    else:
        macro_bias = "MIXED"

    notes = []
    if real_yield.status == "UNAVAILABLE":
        notes.append(real_yield.note)
    if cal_err:
        notes.append(cal_err)

    return FundamentalAnalysisOutput(
        dxy=dxy,
        us10y_nominal=us10y,
        us10y_real_yield=real_yield,
        macro_bias_for_gold=macro_bias,
        high_impact_news_within_60m=near_news,
        upcoming_events=events,
        fed_announcements=fed,
        news=news,
        speeches=speeches,
        last_refresh_ist=now_ist,
        limitations=" ".join(notes),
    )
