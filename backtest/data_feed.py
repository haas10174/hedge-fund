"""
Historical data feed — replays OHLCV bar by bar.
Simulates market data flow voor het backtest event loop.

Elke bar bevat: date, OHLCV per ticker, volume, features.
De engine consumeert bars sequentieel — geen lookahead bias mogelijk.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Bar:
    """Één tijdstap in de backtest."""
    date: pd.Timestamp
    open: pd.Series     # ticker -> open price
    high: pd.Series
    low: pd.Series
    close: pd.Series
    volume: pd.Series
    bar_index: int
    is_last: bool = False


@dataclass
class DataFeedConfig:
    start: str
    end: str
    warmup_bars: int = 252          # bars voor het backtest window (niet geëvalueerd)
    interval: str = "1d"


class HistoricalDataFeed:
    """
    Laadt historische OHLCV data en replays bar-for-bar.
    Geen lookahead bias: agents ontvangen alleen data t/m huidige bar.
    """

    def __init__(
        self,
        prices: pd.DataFrame,           # adj close, tickers als kolommen
        opens: pd.DataFrame | None = None,
        highs: pd.DataFrame | None = None,
        lows: pd.DataFrame | None = None,
        volumes: pd.DataFrame | None = None,
        config: DataFeedConfig | None = None,
    ) -> None:
        self._prices = prices.sort_index()
        self._opens = opens.sort_index() if opens is not None else prices.sort_index()
        self._highs = highs.sort_index() if highs is not None else prices.sort_index()
        self._lows = lows.sort_index() if lows is not None else prices.sort_index()
        self._volumes = volumes.sort_index() if volumes is not None else pd.DataFrame(
            np.ones_like(prices.values) * 1_000_000,
            index=prices.index,
            columns=prices.columns,
        )
        self.config = config or DataFeedConfig(
            start=str(prices.index[0].date()),
            end=str(prices.index[-1].date()),
        )
        self._tickers = prices.columns.tolist()
        self._current_idx: int = 0

    @property
    def tickers(self) -> list[str]:
        return self._tickers

    @property
    def total_bars(self) -> int:
        return len(self._prices)

    @property
    def eval_bars(self) -> int:
        return max(0, len(self._prices) - self.config.warmup_bars)

    def prices_up_to(self, idx: int) -> pd.DataFrame:
        """Geeft alle prijzen t/m bar idx — geen lookahead."""
        return self._prices.iloc[: idx + 1]

    def returns_up_to(self, idx: int) -> pd.DataFrame:
        """Log returns t/m bar idx."""
        prices = self.prices_up_to(idx)
        return np.log(prices / prices.shift(1)).dropna()

    def __iter__(self) -> Iterator[Bar]:
        n = len(self._prices)
        for i in range(n):
            row_date = self._prices.index[i]
            is_last = i == n - 1

            yield Bar(
                date=row_date,
                open=self._opens.iloc[i],
                high=self._highs.iloc[i],
                low=self._lows.iloc[i],
                close=self._prices.iloc[i],
                volume=self._volumes.iloc[i],
                bar_index=i,
                is_last=is_last,
            )

    def in_warmup(self, bar_index: int) -> bool:
        return bar_index < self.config.warmup_bars

    @classmethod
    def from_yfinance(
        cls,
        tickers: list[str],
        start: str,
        end: str,
        warmup_bars: int = 252,
    ) -> "HistoricalDataFeed":
        import yfinance as yf

        logger.info("Downloading data: %d tickers %s → %s", len(tickers), start, end)
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"].dropna(how="all", axis=1)
            open_ = raw["Open"].reindex(columns=close.columns)
            high = raw["High"].reindex(columns=close.columns)
            low = raw["Low"].reindex(columns=close.columns)
            volume = raw["Volume"].reindex(columns=close.columns)
        else:
            close = raw[["Close"]].rename(columns={"Close": tickers[0]})
            open_ = raw[["Open"]].rename(columns={"Open": tickers[0]})
            high = raw[["High"]].rename(columns={"High": tickers[0]})
            low = raw[["Low"]].rename(columns={"Low": tickers[0]})
            volume = raw[["Volume"]].rename(columns={"Volume": tickers[0]})

        # Drop tickers met te veel missende waarden
        min_obs = warmup_bars + 63
        close = close.dropna(thresh=min_obs, axis=1)
        available = close.columns.tolist()

        logger.info("Data loaded: %d tickers, %d bars", len(available), len(close))

        return cls(
            prices=close,
            opens=open_.reindex(columns=available),
            highs=high.reindex(columns=available),
            lows=low.reindex(columns=available),
            volumes=volume.reindex(columns=available),
            config=DataFeedConfig(start=start, end=end, warmup_bars=warmup_bars),
        )
