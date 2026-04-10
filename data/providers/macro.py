"""FRED macro data provider."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

from config.constants import MACRO_SERIES

logger = logging.getLogger(__name__)


class MacroDataProvider:
    def __init__(self, fred_api_key: str = "") -> None:
        self._key = fred_api_key
        self._fred = None
        if fred_api_key:
            try:
                from fredapi import Fred
                self._fred = Fred(api_key=fred_api_key)
            except ImportError:
                logger.warning("fredapi not installed")

    def get_macro_snapshot(self, lookback_days: int = 252) -> dict[str, dict]:
        if not self._fred:
            return {}

        end = datetime.today()
        start = end - timedelta(days=lookback_days)
        result = {}

        for series_id, name in MACRO_SERIES.items():
            try:
                s = self._fred.get_series(series_id, start, end)
                s = s.dropna()
                if len(s) == 0:
                    continue
                latest = float(s.iloc[-1])
                z_score = (latest - s.mean()) / (s.std() + 1e-10)
                mom_3m = float(s.pct_change(63).iloc[-1]) if len(s) > 63 else 0.0
                result[series_id] = {
                    "name": name,
                    "latest": latest,
                    "z_score": round(z_score, 2),
                    "3m_change": round(mom_3m, 4),
                    "1y_mean": round(float(s.mean()), 4),
                }
            except Exception as e:
                logger.warning("FRED series %s failed: %s", series_id, e)

        # Derived signals
        if "DGS10" in result and "DGS2" in result:
            result["YIELD_CURVE_SLOPE"] = {
                "name": "10Y-2Y Slope",
                "latest": result["DGS10"]["latest"] - result["DGS2"]["latest"],
                "z_score": 0.0,
                "3m_change": 0.0,
                "1y_mean": 0.0,
            }

        return result
