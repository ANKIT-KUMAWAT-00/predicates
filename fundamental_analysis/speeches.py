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


