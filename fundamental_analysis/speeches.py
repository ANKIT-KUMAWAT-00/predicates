from __future__ import annotations

import asyncio
import email.utils
import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

IST = ZoneInfo("Asia/Kolkata")

SPEECH_NOISE_TERMS = (
    "economics contest",
    "ucla students",
    "high school",
    "quiz",
    "podcast",
    "framed sign",
    "portrait",
)

POLICY_TERMS = (
    "fed",
    "fomc",
    "powell",
    "warsh",
    "bowman",
    "cook",
    "waller",
    "jefferson",
    "williams",
    "bostic",
    "kashkari",
    "treasury",
    "bessent",
    "yellen",
    "trump",
    "white house",
    "interest rate",
    "rate hike",
    "rate cut",
    "inflation",
    "monetary policy",
    "tariff",
    "dollar",
    "yield",
    "gold",
)

HAWKISH_PATTERNS = [
    (r"\b(raise interest rates|raise rates|rate hike|hike rates|tighten|hawkish|higher for longer|restrictive)\b", 0.55, "Hawkish rate/policy stance favors higher USD & yields (bearish gold)"),
    (r"\b(inflation remains (elevated|high|sticky)|upside risk to inflation|fight inflation|price stability)\b", 0.35, "Inflation vigilance delays easing (bearish gold)"),
    (r"\b(strong(er)? dollar|defend the dollar)\b", 0.35, "Pro-USD remarks weigh on XAUUSD"),
]

DOVISH_PATTERNS = [
    (r"\b(cut interest rates|lower(ing)? (interest )?rates|rate cut|dovish|easing|accommodative|insists on lowering)\b", 0.55, "Dovish / rate-cut pressure supports non-yielding gold"),
    (r"\b(downside risk to (employment|jobs|growth)|cooling labor|slowing economy)\b", 0.35, "Growth/labor concern supports Fed easing (bullish gold)"),
    (r"\b(tariff|trade war|geopolitical|uncertainty|weaker dollar)\b", 0.30, "Tariff/policy uncertainty drives safe-haven gold demand"),
]


class SpeechItem(BaseModel):
    title: str
    speaker_or_source: str
    category: Literal["FED_SPEECH", "FED_TESTIMONY", "US_POLICY_REMARKS"]
    url: str
    published_ist: str
    age_hours: float
    is_recent: bool
    policy_tone: Literal["HAWKISH", "DOVISH", "MIXED_VOLATILITY", "NEUTRAL"]
    gold_impact: Literal["BEARISH_FOR_GOLD", "BULLISH_FOR_GOLD", "MIXED_VOLATILITY", "NEUTRAL"]
    impact_score: float = Field(..., ge=-1.0, le=1.0)
    excerpt: str
    scraped_transcript: bool = False
    expected_market_effect: str


class USSpeechesOutput(BaseModel):
    overall_tone: Literal["HAWKISH", "DOVISH", "MIXED_VOLATILITY", "NEUTRAL"]
    tone_score: float = Field(..., ge=-1.0, le=1.0)
    recent_speech_active: bool = False
    top_speech: Optional[SpeechItem] = None
    speeches: List[SpeechItem] = Field(default_factory=list)
    summary: str = ""
    last_refresh_ist: str = ""


class _FedParagraphParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_p = False
        self._skip = False
        self._buf: List[str] = []
        self.paragraphs: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in {"script", "style", "nav", "header", "footer"}:
            self._skip = True
        elif t == "p" and not self._skip:
            self._in_p = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "nav", "header", "footer"}:
            self._skip = False
        elif t == "p" and self._in_p:
            self._in_p = False
            txt = " ".join("".join(self._buf).split())
            if len(txt) >= 65 and "official websites use .gov" not in txt.lower() and "secure .gov websites" not in txt.lower():
                self.paragraphs.append(txt)

    def handle_data(self, data: str) -> None:
        if self._in_p and not self._skip:
            self._buf.append(data)


def _clean(raw: str) -> str:
    txt = html.unescape(raw or "")
    return " ".join(re.sub(r"<[^>]+>", " ", txt).split())


def _parse_dt(raw: str) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def classify_speech_tone(title: str, body: str) -> tuple[
    Literal["HAWKISH", "DOVISH", "MIXED_VOLATILITY", "NEUTRAL"],
    Literal["BEARISH_FOR_GOLD", "BULLISH_FOR_GOLD", "MIXED_VOLATILITY", "NEUTRAL"],
    float,
    str,
]:
    text = f"{title}. {body}".lower()
    hawk = 0.0
    dove = 0.0
    hawk_reasons: List[str] = []
    dove_reasons: List[str] = []

    for pat, wt, msg in HAWKISH_PATTERNS:
        if re.search(pat, text):
            hawk += wt
            if msg not in hawk_reasons:
                hawk_reasons.append(msg)

    for pat, wt, msg in DOVISH_PATTERNS:
        if re.search(pat, text):
            dove += wt
            if msg not in dove_reasons:
                dove_reasons.append(msg)

    # Net impact on gold (+ bullish/dovish, - bearish/hawkish)
    net = max(-1.0, min(1.0, dove - hawk))

    if hawk >= 0.35 and dove >= 0.35:
        return (
            "MIXED_VOLATILITY",
            "MIXED_VOLATILITY",
            round(net, 3),
            "Conflicting hawkish Fed vs dovish/tariff US policy remarks — high two-way XAUUSD volatility risk.",
        )
    if net <= -0.25:
        return (
            "HAWKISH",
            "BEARISH_FOR_GOLD",
            round(net, 3),
            hawk_reasons[0] if hawk_reasons else "Hawkish US/Fed policy tone weighs on XAUUSD.",
        )
    if net >= 0.25:
        return (
            "DOVISH",
            "BULLISH_FOR_GOLD",
            round(net, 3),
            dove_reasons[0] if dove_reasons else "Dovish / uncertainty US policy tone supports XAUUSD.",
        )
    return (
        "NEUTRAL",
        "NEUTRAL",
        0.0,
        "Regulatory or general remarks with limited immediate monetary rate signal.",
    )


async def _scrape_fed_speech(client: httpx.AsyncClient, url: str) -> Optional[str]:
    if not url or "federalreserve.gov" not in url:
        return None
    try:
        resp = await client.get(url, timeout=5.0, follow_redirects=True)
        if resp.status_code != 200:
            return None
        parser = _FedParagraphParser()
        parser.feed(resp.text[:180_000])
        if not parser.paragraphs:
            return None
        joined = " ".join(parser.paragraphs[:4])
        return joined[:520] + ("..." if len(joined) > 520 else "")
    except Exception:
        return None


_SPEECH_CACHE: Optional[USSpeechesOutput] = None
_SPEECH_CACHE_TS: float = 0.0


async def fetch_us_speeches(force: bool = False) -> USSpeechesOutput:
    global _SPEECH_CACHE, _SPEECH_CACHE_TS
    now_utc = datetime.now(timezone.utc)
    now_ts = now_utc.timestamp()

    if not force and _SPEECH_CACHE is not None and (now_ts - _SPEECH_CACHE_TS) < 180.0:
        return _SPEECH_CACHE

    sources = [
        ("FED_SPEECH", "https://www.federalreserve.gov/feeds/speeches.xml"),
        ("FED_TESTIMONY", "https://www.federalreserve.gov/feeds/testimony.xml"),
        (
            "US_POLICY_REMARKS",
            "https://news.google.com/rss/search?q=(%22Powell%22+OR+%22Warsh%22+OR+%22Fed+Governor%22+OR+%22FOMC%22+OR+%22Treasury+Secretary%22+OR+%22Federal+Reserve%22)+(speaks+OR+speech+OR+remarks+OR+says+OR+warns+OR+testimony+OR+rates+OR+inflation+OR+tariff)+when:2d&hl=en-US&gl=US&ceid=US:en",
        ),
    ]

    raw_items: List[dict] = []
    async with httpx.AsyncClient(
        timeout=8.0,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
    ) as client:
        resps = await asyncio.gather(*(client.get(u) for _, u in sources), return_exceptions=True)

        for (cat, _), resp in zip(sources, resps):
            if isinstance(resp, Exception) or resp.status_code != 200:
                continue
            try:
                root = ET.fromstring(resp.text)
            except Exception:
                continue

            for item in root.findall(".//item")[:15]:
                title = _clean(item.findtext("title") or "")
                link = (item.findtext("link") or "").strip()
                desc = _clean(item.findtext("description") or "")
                pub_dt = _parse_dt(item.findtext("pubDate") or "")
                if not title:
                    continue

                lc = f"{title} {desc}".lower()
                if any(noise in lc for noise in SPEECH_NOISE_TERMS):
                    continue
                if cat == "US_POLICY_REMARKS" and not any(t in lc for t in POLICY_TERMS):
                    continue

                speaker = "Federal Reserve"
                if cat in {"FED_SPEECH", "FED_TESTIMONY"} and "," in title:
                    speaker = title.split(",", 1)[0].strip()
                elif cat == "US_POLICY_REMARKS" and " - " in title:
                    parts = title.rsplit(" - ", 1)
                    if len(parts[1]) <= 35:
                        title, speaker = parts[0].strip(), parts[1].strip()

                age_hrs = max(0.0, (now_utc - pub_dt).total_seconds() / 3600.0)
                if cat == "US_POLICY_REMARKS" and age_hrs > 48.0:
                    continue

                raw_items.append(
                    {
                        "title": title,
                        "speaker": speaker,
                        "category": cat,
                        "url": link,
                        "desc": desc,
                        "pub_dt": pub_dt,
                        "age_hrs": age_hrs,
                    }
                )

        # Deduplicate & scrape official Fed speech transcripts
        seen = set()
        deduped: List[dict] = []
        raw_items.sort(key=lambda x: x["age_hrs"])
        for it in raw_items:
            norm = re.sub(r"[^a-z0-9 ]", "", it["title"].lower())[:44].strip()
            if norm and norm not in seen:
                seen.add(norm)
                deduped.append(it)

        # Keep both top recent US policy remarks AND official Fed speeches/testimonies
        official = [it for it in deduped if it["category"] in {"FED_SPEECH", "FED_TESTIMONY"}][:4]
        remarks = [it for it in deduped if it["category"] == "US_POLICY_REMARKS"][:8]
        top_raw = remarks + [it for it in official if it not in remarks]
        fed_targets = [it for it in top_raw if "federalreserve.gov" in it["url"]][:4]
        scraped_list = await asyncio.gather(
            *(_scrape_fed_speech(client, it["url"]) for it in fed_targets),
            return_exceptions=True,
        )
        scraped_map = {
            it["url"]: body
            for it, body in zip(fed_targets, scraped_list)
            if isinstance(body, str) and len(body) > 50
        }

    speeches: List[SpeechItem] = []
    score_sum = 0.0
    wt_sum = 0.0
    mixed_recent = False

    for it in top_raw:
        body = scraped_map.get(it["url"]) or it["desc"] or it["title"]
        tone, impact, score, effect = classify_speech_tone(it["title"], body)
        is_recent = it["age_hrs"] <= 24.0
        if is_recent and tone == "MIXED_VOLATILITY":
            mixed_recent = True
        if is_recent and abs(score) > 0:
            w = 1.5 if it["age_hrs"] <= 6.0 else 1.0
            score_sum += score * w
            wt_sum += w

        speeches.append(
            SpeechItem(
                title=it["title"],
                speaker_or_source=it["speaker"],
                category=it["category"],
                url=it["url"],
                published_ist=it["pub_dt"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                age_hours=round(it["age_hrs"], 1),
                is_recent=is_recent,
                policy_tone=tone,
                gold_impact=impact,
                impact_score=score,
                excerpt=body[:400] + ("..." if len(body) > 400 else ""),
                scraped_transcript=it["url"] in scraped_map,
                expected_market_effect=effect,
            )
        )

    agg_score = max(-1.0, min(1.0, score_sum / wt_sum)) if wt_sum > 0 else 0.0
    if mixed_recent and abs(agg_score) < 0.25:
        overall: Literal["HAWKISH", "DOVISH", "MIXED_VOLATILITY", "NEUTRAL"] = "MIXED_VOLATILITY"
    elif agg_score <= -0.20:
        overall = "HAWKISH"
    elif agg_score >= 0.20:
        overall = "DOVISH"
    elif any(s.is_recent and s.policy_tone != "NEUTRAL" for s in speeches):
        overall = "MIXED_VOLATILITY"
    else:
        overall = "NEUTRAL"

    recent_policy = [s for s in speeches if s.is_recent and s.policy_tone != "NEUTRAL"]
    top_sp = recent_policy[0] if recent_policy else (speeches[0] if speeches else None)

    summary = (
        f"US/Fed speech tone: {overall} ({agg_score:+.2f}). "
        + (f"Focus: {top_sp.title} ({top_sp.speaker_or_source}, {top_sp.age_hours}h ago) — {top_sp.expected_market_effect}" if top_sp else "No recent policy speeches.")
    )

    out = USSpeechesOutput(
        overall_tone=overall,
        tone_score=round(agg_score, 3),
        recent_speech_active=len(recent_policy) > 0,
        top_speech=top_sp,
        speeches=speeches,
        summary=summary,
        last_refresh_ist=now_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
    )
    _SPEECH_CACHE = out
    _SPEECH_CACHE_TS = now_ts
    return out
