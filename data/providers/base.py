"""Abstract data provider interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
import pandas as pd


class DataProvider(ABC):
    @abstractmethod
    def get_ohlcv(self, tickers: list[str], start: str, end: str) -> pd.DataFrame: ...

    @abstractmethod
    def get_fundamentals(self, tickers: list[str]) -> dict[str, dict]: ...

    @abstractmethod
    def get_latest_prices(self, tickers: list[str]) -> pd.Series: ...
