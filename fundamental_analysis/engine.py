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


