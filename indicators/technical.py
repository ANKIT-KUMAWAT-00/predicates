from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from market_data.models import Candle


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    return round(float(val), 4)


