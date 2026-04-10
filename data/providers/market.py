"""
Market data provider — IBKR primary, FMP secondary, yfinance emergency fallback.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import TYPE_CHECKING

import pandas as pd

from data.providers.base import DataProvider

if TYPE_CHECKING:
    from data.providers.ibkr import IBKRDataProvider
    from data.providers.fmp import FMPProvider

logger = logging.getLogger(__name__)


class MarketDataProvider(DataProvider):
    """
    Unified market data access with automatic fallback chain:
    1. IBKR (real-time + adjusted historical, most accurate)
    2. FMP (adjusted historical + fundamentals)
    3. yfinance (free fallback, no API key needed)
    """

    def __init__(
        self,
        ibkr: "IBKRDataProvider | None" = None,
        fmp: "FMPProvider | None" = None,
    ) -> None:
        self._ibkr = ibkr
        self._fmp = fmp

    def get_ohlcv(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        # 1. Try IBKR
        if self._ibkr and self._ibkr._connected:
            try:
                result = self._ibkr.get_ohlcv(tickers, start, end, interval)
                if not result.empty:
                    logger.debug("OHLCV from IBKR: %d tickers", len(result.columns))
                    return result
            except Exception as e:
                logger.warning("IBKR OHLCV failed: %s", e)

        # 2. Try FMP
        if self._fmp:
            try:
                result = self._fmp.get_ohlcv(tickers, start, end, interval)
                if not result.empty:
                    logger.debug("OHLCV from FMP: %d tickers", len(result.columns))
                    return result
            except Exception as e:
                logger.warning("FMP OHLCV failed: %s", e)

        # 3. yfinance fallback
        logger.info("Using yfinance fallback for OHLCV")
        return self._yfinance_ohlcv(tickers, start, end, interval)

    def get_latest_prices(self, tickers: list[str]) -> pd.Series:
        if self._ibkr and self._ibkr._connected:
            try:
                prices = self._ibkr.get_latest_prices(tickers)
                if not prices.empty:
                    return prices
            except Exception as e:
                logger.warning("IBKR latest prices failed: %s", e)

        if self._fmp:
            try:
                prices = self._fmp.get_latest_prices(tickers)
                if not prices.empty:
                    return prices
            except Exception as e:
                logger.warning("FMP latest prices failed: %s", e)

        return self._yfinance_latest(tickers)

    def get_fundamentals(self, tickers: list[str]) -> dict[str, dict]:
        if self._fmp:
            try:
                return self._fmp.get_fundamentals(tickers)
            except Exception as e:
                logger.warning("FMP fundamentals failed: %s", e)

        if self._ibkr and self._ibkr._connected:
            try:
                return self._ibkr.get_fundamentals(tickers)
            except Exception as e:
                logger.warning("IBKR fundamentals failed: %s", e)

        return self._yfinance_fundamentals(tickers)

    # ─── yfinance fallback ────────────────────────────────────────

    @staticmethod
    def _yfinance_ohlcv(tickers: list[str], start: str, end: str, interval: str) -> pd.DataFrame:
        try:
            import yfinance as yf
            data = yf.download(tickers, start=start, end=end, interval=interval,
                               auto_adjust=True, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                return data["Close"].dropna(how="all")
            return data[["Close"]].rename(columns={"Close": tickers[0]})
        except Exception as e:
            logger.error("yfinance fallback failed: %s", e)
            return pd.DataFrame()

    @staticmethod
    def _yfinance_latest(tickers: list[str]) -> pd.Series:
        try:
            import yfinance as yf
            data = yf.download(tickers, period="2d", auto_adjust=True, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                return data["Close"].iloc[-1]
            return data["Close"].iloc[[-1]].squeeze()
        except Exception:
            return pd.Series(dtype=float)

    @staticmethod
    def _yfinance_fundamentals(tickers: list[str]) -> dict[str, dict]:
        try:
            import yfinance as yf
            results = {}
            for ticker in tickers:
                info = yf.Ticker(ticker).info
                results[ticker] = {
                    "pe_ratio": info.get("trailingPE"),
                    "pb_ratio": info.get("priceToBook"),
                    "roe": info.get("returnOnEquity"),
                    "roa": info.get("returnOnAssets"),
                    "gross_margin": info.get("grossMargins"),
                    "debt_to_equity": info.get("debtToEquity"),
                    "market_cap": info.get("marketCap"),
                    "sector": info.get("sector"),
                    "beta": info.get("beta"),
                }
            return results
        except Exception:
            return {}
