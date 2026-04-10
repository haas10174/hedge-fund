"""
Interactive Brokers data provider via ib_insync.
Primary data source for real-time + historical price data.

Requirements:
- TWS or IB Gateway running locally (paper or live)
- pip install ib_insync
- IBKR account via IBKR Ireland (for Belgian residents)

Ports:
  TWS paper:  7497
  TWS live:   7496
  Gateway paper: 4002
  Gateway live:  4001
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, date

import pandas as pd

from data.providers.base import DataProvider

logger = logging.getLogger(__name__)

# Bar size mapping: interval string -> IBKR barSize
_BAR_SIZE = {
    "1d": "1 day",
    "1h": "1 hour",
    "15m": "15 mins",
    "5m": "5 mins",
    "1m": "1 min",
}

# Duration string for IBKR (based on lookback)
def _duration(start: str, end: str) -> str:
    try:
        d_start = datetime.strptime(start, "%Y-%m-%d")
        d_end = datetime.strptime(end, "%Y-%m-%d")
        days = (d_end - d_start).days + 1
        if days <= 30:
            return f"{days} D"
        elif days <= 365:
            months = max(1, days // 30)
            return f"{months} M"
        else:
            years = max(1, days // 365)
            return f"{years} Y"
    except Exception:
        return "1 Y"


class IBKRDataProvider(DataProvider):
    """
    Wraps ib_insync for historical + real-time data.
    Connects to TWS or IB Gateway.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7497, client_id: int = 10) -> None:
        self._host = host
        self._port = port
        self._client_id = client_id
        self._ib = None
        self._connected = False

    def connect(self) -> bool:
        try:
            from ib_insync import IB
            self._ib = IB()
            self._ib.connect(self._host, self._port, clientId=self._client_id, readonly=True)
            self._connected = True
            logger.info("IBKR connected: %s:%d (clientId=%d)", self._host, self._port, self._client_id)
            return True
        except Exception as e:
            logger.error("IBKR connection failed: %s", e)
            logger.info("→ Is TWS or IB Gateway running? Port %d?", self._port)
            return False

    def disconnect(self) -> None:
        if self._ib and self._connected:
            self._ib.disconnect()
            self._connected = False

    def get_ohlcv(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        if not self._connected or not self._ib:
            logger.warning("IBKR not connected — returning empty DataFrame")
            return pd.DataFrame()

        from ib_insync import Stock

        bar_size = _BAR_SIZE.get(interval, "1 day")
        duration = _duration(start, end)
        frames: dict[str, pd.Series] = {}

        for ticker in tickers:
            try:
                contract = Stock(ticker, "SMART", "USD")
                self._ib.qualifyContracts(contract)
                bars = self._ib.reqHistoricalData(
                    contract,
                    endDateTime="",
                    durationStr=duration,
                    barSizeSetting=bar_size,
                    whatToShow="ADJUSTED_LAST",
                    useRTH=True,
                    formatDate=1,
                )
                if bars:
                    df = pd.DataFrame(bars)[["date", "close"]].set_index("date")
                    df.index = pd.to_datetime(df.index)
                    frames[ticker] = df["close"]
            except Exception as e:
                logger.warning("IBKR historical data failed for %s: %s", ticker, e)

        if not frames:
            return pd.DataFrame()

        result = pd.DataFrame(frames)
        result.index = pd.to_datetime(result.index)
        return result.sort_index()

    def get_latest_prices(self, tickers: list[str]) -> pd.Series:
        if not self._connected or not self._ib:
            return pd.Series(dtype=float)

        from ib_insync import Stock

        prices: dict[str, float] = {}
        for ticker in tickers:
            try:
                contract = Stock(ticker, "SMART", "USD")
                self._ib.qualifyContracts(contract)
                ticker_obj = self._ib.reqMktData(contract, "", False, False)
                self._ib.sleep(0.5)
                price = ticker_obj.last or ticker_obj.close
                if price and price > 0:
                    prices[ticker] = float(price)
                self._ib.cancelMktData(contract)
            except Exception as e:
                logger.warning("IBKR latest price failed for %s: %s", ticker, e)

        return pd.Series(prices)

    def get_fundamentals(self, tickers: list[str]) -> dict[str, dict]:
        """IBKR fundamentals via Reuters reports (requires data subscription)."""
        if not self._connected or not self._ib:
            return {}

        from ib_insync import Stock
        import xml.etree.ElementTree as ET

        results: dict[str, dict] = {}
        for ticker in tickers:
            try:
                contract = Stock(ticker, "SMART", "USD")
                self._ib.qualifyContracts(contract)
                xml_data = self._ib.reqFundamentalData(contract, "ReportSnapshot")
                if xml_data:
                    results[ticker] = self._parse_fundamental_xml(xml_data)
            except Exception as e:
                logger.warning("IBKR fundamentals failed for %s: %s", ticker, e)

        return results

    @staticmethod
    def _parse_fundamental_xml(xml_str: str) -> dict:
        """Parse IBKR Reuters fundamental XML into a flat dict."""
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(xml_str)
            result: dict = {}

            # Ratios
            for ratio in root.findall(".//Ratio"):
                field_name = ratio.get("FieldName", "")
                value = ratio.text
                if field_name and value:
                    try:
                        result[field_name.lower()] = float(value)
                    except ValueError:
                        result[field_name.lower()] = value

            # Income statement basics
            for item in root.findall(".//EPS"):
                try:
                    result["eps"] = float(item.text)
                except Exception:
                    pass

            return result
        except Exception:
            return {}

    def is_market_open(self) -> bool:
        if not self._connected or not self._ib:
            return False
        try:
            from ib_insync import Stock
            contract = Stock("SPY", "SMART", "USD")
            self._ib.qualifyContracts(contract)
            details = self._ib.reqContractDetails(contract)
            if details:
                return details[0].tradingHours != ""
        except Exception:
            pass
        return False
