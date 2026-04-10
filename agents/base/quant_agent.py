"""BaseQuantAgent — numpy/pandas compute base for all pure quant agents."""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable

import numpy as np
import pandas as pd

from agents.base.agent import BaseAgent
from config.settings import Settings
from messaging.bus import MessageBus

logger = logging.getLogger(__name__)

_EXECUTOR = ProcessPoolExecutor(max_workers=4)


class BaseQuantAgent(BaseAgent):
    def __init__(self, agent_id: str, bus: MessageBus, cfg: Settings | None = None) -> None:
        super().__init__(agent_id, bus, cfg)
        self._returns_cache: pd.DataFrame | None = None
        self._cov_cache: pd.DataFrame | None = None

    # ─── Numeric Helpers ──────────────────────────────────────────

    @staticmethod
    def compute_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
        if method == "log":
            return np.log(prices / prices.shift(1)).dropna()
        return prices.pct_change().dropna()

    @staticmethod
    def ledoit_wolf_cov(returns: pd.DataFrame) -> pd.DataFrame:
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf()
        lw.fit(returns.values)
        return pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)

    @staticmethod
    def ewm_cov(returns: pd.DataFrame, span: int = 60) -> pd.DataFrame:
        cov = returns.ewm(span=span).cov().iloc[-len(returns.columns):]
        return cov

    @staticmethod
    def cross_sectional_zscore(series: pd.Series) -> pd.Series:
        mu, sigma = series.mean(), series.std()
        if sigma == 0:
            return series * 0
        return (series - mu) / sigma

    @staticmethod
    def winsorize(series: pd.Series, limits: tuple[float, float] = (0.05, 0.05)) -> pd.Series:
        from scipy.stats import mstats
        arr = pd.to_numeric(series, errors="coerce").values.astype(float)
        return pd.Series(
            mstats.winsorize(arr, limits=limits),
            index=series.index,
        )

    async def run_in_process(self, fn: Callable, *args: Any) -> Any:
        """Offload CPU-heavy computation to process pool (bypasses GIL)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_EXECUTOR, fn, *args)
