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

