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

