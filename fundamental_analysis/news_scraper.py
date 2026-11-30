from __future__ import annotations

import asyncio
import email.utils
import html
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

IST = ZoneInfo("Asia/Kolkata")

RELEVANCE_TERMS = (
    "gold",
    "xau",
    "xauusd",
    "bullion",
    "precious metal",
    "fed",
    "federal reserve",
    "fomc",
    "powell",
    "rate hike",
    "rate cut",
    "interest rate",
    "cpi",
    "inflation",
    "pce",
    "nonfarm",
    "payrolls",
    "jobs report",
    "unemployment",
    "treasury",
    "yield",
    "dollar",
    "dxy",
    "central bank",
    "geopolitical",
    "safe-haven",
    "safe haven",
)

NOISE_TERMS = (
    "scam",
    "jewelry",
    "jewellery",
    "engagement ring",
    "necklace",
    "bracelet",
    "minecraft",
    "olympic",
    "gold medal",
    "iphone",
)

BEARISH_GOLD_PATTERNS = [
    (r"\b(rate hike|increase interest rates|hawkish|higher for longer|tightening)\b", 0.55, "Hawkish Fed / higher-for-longer rates raise gold opportunity cost"),
    (r"\b(yields? (rise|rising|surge|jump|climb|higher)|higher treasury yields?)\b", 0.45, "Rising US Treasury yields pressure non-yielding gold"),
    (r"\b(dollar (rallies|surges|strengthens|climbs|gains|rebounds)|stronger usd|dxy (rises|climbs|jumps))\b", 0.45, "Stronger US Dollar weighs on USD-denominated XAUUSD"),
    (r"\b(hotter[- ]than[- ]expected|sticky inflation|cpi (beats|surges|accelerates)|stronger jobs)\b", 0.40, "Hot US macro data lowers Fed rate-cut odds"),
    (r"\b(gold(?:\s+prices?)?\s+(falls|drops|retreats|slips|sinks|tumbles|surrenders|snaps\s+\S+\s+gains|declines))\b", 0.35, "Active selling pressure / pullback reported in gold"),
    (r"\b(ceasefire|peace deal|de-escalation|risk[- ]on rally)\b", 0.30, "Reduced geopolitical risk eases safe-haven bid"),
]

BULLISH_GOLD_PATTERNS = [
    (r"\b(rate cut|dovish|easing|pivot|pause hikes|cut interest rates)\b", 0.55, "Dovish Fed / rate-cut expectations support gold"),
    (r"\b(yields? (fall|drop|turn lower|decline|retreat|slump)|lower treasury yields?)\b", 0.45, "Falling Treasury yields reduce opportunity cost of holding gold"),
    (r"\b(dollar (falls|drops|weakens|slides|loses momentum|retreats)|weaker usd|dxy (falls|drops))\b", 0.45, "Weaker US Dollar lifts XAUUSD purchasing demand"),
    (r"\b(central bank\S*\s+.*(buys|buying|reserves|accumulation|purchase)|china buys .* gold)\b", 0.45, "Central bank gold accumulation supports structural demand"),
    (r"\b(safe[- ]haven|geopolitical (risk|tension|conflict|escalation)|war|tariff shock)\b", 0.45, "Safe-haven inflows on geopolitical or macro uncertainty"),
    (r"\b(softer[- ]than[- ]expected|cooling inflation|weak jobs|recession fears|stagflation)\b", 0.40, "Softer US growth/inflation boosts Fed easing expectations"),
    (r"\b(gold(?:\s+prices?)?\s+(rallies|surges|jumps|climbs|rebounds|hits record|gains|rise|reclaim))\b", 0.35, "Active bullish momentum reported in gold"),
]

ANTI_BOT_MARKERS = (
    "captcha",
    "verify you are human",
    "cloudflare",
    "access denied",
    "enable javascript",
    "robot check",
)


class NewsArticle(BaseModel):
    title: str
    source: str
    url: str
    published_utc: str
    published_ist: str
    age_minutes: int
    is_breaking: bool
    extracted_summary: str
    scraped_full_article: bool = False
    impact: Literal["BULLISH_FOR_GOLD", "BEARISH_FOR_GOLD", "MIXED_VOLATILITY", "NEUTRAL"]
    impact_score: float = Field(..., ge=-1.0, le=1.0)
    causal_drivers: List[str] = Field(default_factory=list)
    expected_market_effect: str


class NewsIntelligenceOutput(BaseModel):
    sentiment: Literal["BULLISH", "BEARISH", "MIXED", "NEUTRAL"]
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    breaking_news_active: bool = False
    breaking_focus: Optional[NewsArticle] = None
    articles: List[NewsArticle] = Field(default_factory=list)
    summary: str = ""
    last_refresh_ist: str = ""


class _ParagraphExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_p = False
        self._skip = False
        self._curr: List[str] = []
        self.paragraphs: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "nav", "footer", "header"}:
            self._skip = True
        elif t == "p" and not self._skip:
            self._in_p = True
            self._curr = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "nav", "footer", "header"}:
            self._skip = False
        elif t == "p" and self._in_p:
            self._in_p = False
            txt = " ".join("".join(self._curr).split())
            if len(txt) >= 55:
                self.paragraphs.append(txt)

    def handle_data(self, data: str) -> None:
        if self._in_p and not self._skip:
            self._curr.append(data)


def _clean_html_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return " ".join(txt.split())


def _parse_pubdate(raw_date: str) -> datetime:
    if not raw_date:
        return datetime.now(timezone.utc)
    try:
        dt = email.utils.parsedate_to_datetime(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


async def _scrape_article_body(client: httpx.AsyncClient, url: str) -> Optional[str]:
    """Fetch readable article paragraphs from direct public URLs (never bypasses anti-bot/CAPTCHA)."""
    if not url or "news.google.com" in url:
        return None
    try:
        resp = await client.get(url, timeout=4.5, follow_redirects=True)
        if resp.status_code != 200:
            return None
        body = resp.text[:160_000]
        lower = body.lower()
        if any(marker in lower for marker in ANTI_BOT_MARKERS):
            return None
        parser = _ParagraphExtractor()
        parser.feed(body)
        useful = [
            p for p in parser.paragraphs
            if not any(junk in p.lower() for junk in ("cookie", "subscribe", "sign in", "all rights reserved", "terms of use"))
        ]
        if not useful:
            return None
        joined = " ".join(useful[:3])
        return joined[:520] + ("..." if len(joined) > 520 else "")
    except Exception:
        return None


def classify_news_impact(title: str, body: str) -> tuple[
    Literal["BULLISH_FOR_GOLD", "BEARISH_FOR_GOLD", "MIXED_VOLATILITY", "NEUTRAL"],
    float,
    List[str],
    str,
]:
    text = f"{title}. {body}".lower()
    bull_score = 0.0
    bear_score = 0.0
    bull_drivers: List[str] = []
    bear_drivers: List[str] = []

    for pat, wt, reason in BULLISH_GOLD_PATTERNS:
        if re.search(pat, text):
            bull_score += wt
            if reason not in bull_drivers:
                bull_drivers.append(reason)

    for pat, wt, reason in BEARISH_GOLD_PATTERNS:
        if re.search(pat, text):
            bear_score += wt
            if reason not in bear_drivers:
                bear_drivers.append(reason)

    net = max(-1.0, min(1.0, bull_score - bear_score))

    if bull_score >= 0.35 and bear_score >= 0.35 and abs(net) < 0.25:
        impact: Literal["BULLISH_FOR_GOLD", "BEARISH_FOR_GOLD", "MIXED_VOLATILITY", "NEUTRAL"] = "MIXED_VOLATILITY"
        drivers = (bear_drivers[:2] + bull_drivers[:2])[:3]
        effect = "Conflicting bullish and bearish macro drivers; expect elevated two-way XAUUSD volatility."
    elif net >= 0.20:
        impact = "BULLISH_FOR_GOLD"
        drivers = bull_drivers[:3]
        effect = bull_drivers[0] if bull_drivers else "Bullish macro/safe-haven catalyst for XAUUSD."
    elif net <= -0.20:
        impact = "BEARISH_FOR_GOLD"
        drivers = bear_drivers[:3]
        effect = bear_drivers[0] if bear_drivers else "Bearish yield/USD/Fed catalyst weighing on XAUUSD."
    elif any(k in text for k in ("fed", "fomc", "cpi", "nfp", "nonfarm", "pce", "powell")):
        impact = "MIXED_VOLATILITY"
        drivers = (bear_drivers + bull_drivers)[:3]
        effect = "High-importance US macro catalyst in focus; directional move depends on tone/actuals."
    else:
        impact = "NEUTRAL"
        drivers = []
        effect = "Background market coverage with limited immediate directional catalyst."

    return impact, round(net, 3), drivers, effect


_NEWS_CACHE: Optional[NewsIntelligenceOutput] = None
_NEWS_CACHE_TS: float = 0.0


async def fetch_live_gold_news(force: bool = False) -> NewsIntelligenceOutput:
    global _NEWS_CACHE, _NEWS_CACHE_TS
    now_utc = datetime.now(timezone.utc)
    now_ts = now_utc.timestamp()

    if not force and _NEWS_CACHE is not None and (now_ts - _NEWS_CACHE_TS) < 120.0:
        return _NEWS_CACHE

    feeds = [
        ("FXStreet", "https://www.fxstreet.com/rss/news"),
        (
            "Google News (Gold/Fed)",
            "https://news.google.com/rss/search?q=gold+price+OR+XAUUSD+OR+Federal+Reserve+when:1d&hl=en-US&gl=US&ceid=US:en",
        ),
        (
            "Google News (US Macro)",
            "https://news.google.com/rss/search?q=US+CPI+OR+FOMC+OR+Treasury+yields+OR+dollar+index+when:1d&hl=en-US&gl=US&ceid=US:en",
        ),
        (
            "Yahoo Finance",
            "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F,DX-Y.NYB,%5ETNX&region=US&lang=en-US",
        ),
        ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ]

    raw_items: List[dict] = []
    async with httpx.AsyncClient(
        timeout=8.0,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
    ) as client:
        responses = await asyncio.gather(
            *(client.get(url) for _, url in feeds),
            return_exceptions=True,
        )

        for (src_label, _), resp in zip(feeds, responses):
            if isinstance(resp, Exception) or resp.status_code != 200:
                continue
            try:
                root = ET.fromstring(resp.text)
            except Exception:
                continue

            for item in root.findall(".//item")[:20]:
                title = _clean_html_text(item.findtext("title") or "")
                link = (item.findtext("link") or "").strip()
                desc = _clean_html_text(item.findtext("description") or "")
                pub_dt = _parse_pubdate(item.findtext("pubDate") or "")
                if not title:
                    continue

                combined_lc = f"{title} {desc}".lower()
                if any(noise in combined_lc for noise in NOISE_TERMS):
                    continue

                rel_hits = sum(1 for term in RELEVANCE_TERMS if term in combined_lc)
                is_gold_explicit = any(g in combined_lc for g in ("gold", "xau", "bullion"))
                if rel_hits == 0:
                    continue

                # Extract real publisher if Google News formatted "Headline - Publisher"
                item_source = src_label
                if src_label.startswith("Google News") and " - " in title:
                    parts = title.rsplit(" - ", 1)
                    if len(parts[1]) <= 35:
                        title, item_source = parts[0].strip(), parts[1].strip()

                age_min = max(0, int((now_utc - pub_dt).total_seconds() // 60))
                if age_min > 2880:  # ignore stale news > 48h
                    continue

                raw_items.append(
                    {
                        "title": title,
                        "source": item_source,
                        "url": link,
                        "desc": desc,
                        "pub_dt": pub_dt,
                        "age_min": age_min,
                        "priority": (2 if is_gold_explicit else 1) * math.exp(-age_min / 360.0) + rel_hits * 0.1,
                    }
                )

        # Deduplicate by normalized title prefix, preferring direct publisher URLs with descriptions
        seen_map: dict[str, dict] = {}
        raw_items.sort(key=lambda x: ("news.google.com" in x["url"], -len(x["desc"]), x["age_min"]))
        for it in raw_items:
            norm = re.sub(r"[^a-z0-9 ]", "", it["title"].lower().split("|")[0])[:44].strip()
            if norm and norm not in seen_map:
                seen_map[norm] = it
        deduped = list(seen_map.values())

        # Prioritize direct + recent + gold-explicit stories, and scrape direct article text for top 5
        deduped.sort(key=lambda x: x["priority"], reverse=True)
        top_items = deduped[:12]

        direct_targets = [it for it in top_items if "news.google.com" not in it["url"]][:6]
        scraped_bodies = await asyncio.gather(
            *(_scrape_article_body(client, it["url"]) for it in direct_targets),
            return_exceptions=True,
        )
        scraped_map = {}
        for it, body in zip(direct_targets, scraped_bodies):
            if isinstance(body, str) and len(body) > 40:
                scraped_map[it["url"]] = body

    articles: List[NewsArticle] = []
    weighted_sum = 0.0
    weight_total = 0.0

    for it in top_items:
        scraped_txt = scraped_map.get(it["url"])
        summary_txt = scraped_txt or it["desc"] or it["title"]
        if summary_txt.lower() == it["title"].lower() and it["desc"]:
            summary_txt = it["desc"]

        impact, score, drivers, effect = classify_news_impact(it["title"], summary_txt)
        is_breaking = it["age_min"] <= 150

        # Recency + gold-relevance weight for aggregate news bias
        gold_mult = 1.6 if any(g in it["title"].lower() for g in ("gold", "xau")) else 0.9
        recency_w = math.exp(-it["age_min"] / 300.0) * gold_mult
        if abs(score) > 0:
            weighted_sum += score * recency_w
            weight_total += recency_w

        articles.append(
            NewsArticle(
                title=it["title"],
                source=it["source"],
                url=it["url"],
                published_utc=it["pub_dt"].isoformat(),
                published_ist=it["pub_dt"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                age_minutes=it["age_min"],
                is_breaking=is_breaking,
                extracted_summary=summary_txt[:420] + ("..." if len(summary_txt) > 420 else ""),
                scraped_full_article=bool(scraped_txt),
                impact=impact,
                impact_score=score,
                causal_drivers=drivers,
                expected_market_effect=effect,
            )
        )

    articles.sort(key=lambda a: a.age_minutes)
    agg_score = max(-1.0, min(1.0, weighted_sum / weight_total)) if weight_total > 0 else 0.0

    if agg_score >= 0.18:
        sentiment: Literal["BULLISH", "BEARISH", "MIXED", "NEUTRAL"] = "BULLISH"
    elif agg_score <= -0.18:
        sentiment = "BEARISH"
    elif any(a.impact in {"BULLISH_FOR_GOLD", "BEARISH_FOR_GOLD", "MIXED_VOLATILITY"} for a in articles[:5]):
        sentiment = "MIXED"
    else:
        sentiment = "NEUTRAL"

    breaking_candidates = [a for a in articles if a.is_breaking and a.impact != "NEUTRAL"]
    breaking_focus = breaking_candidates[0] if breaking_candidates else (articles[0] if articles else None)

    summary_str = (
        f"News sentiment is {sentiment} ({agg_score:+.2f}) across {len(articles)} recent Gold/Macro articles. "
        + (f"Top focus ({breaking_focus.age_minutes}m ago): {breaking_focus.title} — {breaking_focus.expected_market_effect}" if breaking_focus else "No recent breaking gold news found.")
    )

    out = NewsIntelligenceOutput(
        sentiment=sentiment,
        sentiment_score=round(agg_score, 3),
        breaking_news_active=len(breaking_candidates) > 0,
        breaking_focus=breaking_focus,
        articles=articles,
        summary=summary_str,
        last_refresh_ist=now_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
    )
    _NEWS_CACHE = out
    _NEWS_CACHE_TS = now_ts
    return out
