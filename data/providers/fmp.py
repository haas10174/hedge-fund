"""
Financial Modeling Prep (FMP) — primary fundamentals + earnings + economic data.
https://financialmodelingprep.com/developer/docs

API versie: stable/ endpoints (vereist voor accounts aangemaakt na augustus 2025)
Free tier: 250 calls/day
Starter ($14/mo): hogere limieten + full historical
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import requests

from data.providers.base import DataProvider

logger = logging.getLogger(__name__)

FMP_STABLE = "https://financialmodelingprep.com/stable"


class FMPProvider(DataProvider):
    """Financial Modeling Prep — fundamentals, earnings, SEC, economic data."""

    def __init__(self, api_key: str) -> None:
        self._key = api_key
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})
        self._last_call = 0.0
        self._min_interval = 0.25  # 4 calls/sec conservative (free tier)

    # ─── Core request ─────────────────────────────────────────────

    def _get(self, endpoint: str, params: dict | None = None) -> Any:
        """GET van stable/ endpoint. endpoint zonder leading slash."""
        elapsed = time.time() - self._last_call
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call = time.time()

        p = params or {}
        p["apikey"] = self._key
        url = f"{FMP_STABLE}/{endpoint}?{urlencode(p)}"

        try:
            resp = self._session.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "Error Message" in data:
                logger.warning("FMP error [%s]: %s", endpoint, data["Error Message"])
                return None
            return data
        except Exception as e:
            logger.warning("FMP request failed [%s]: %s", endpoint, e)
            return None

    # ─── Price Data ───────────────────────────────────────────────

    def get_ohlcv(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
    ) -> "pd.DataFrame":
        import pandas as pd

        frames: dict[str, "pd.Series"] = {}

        for ticker in tickers:
            if interval == "1d":
                data = self._get("historical-price-eod/full", {
                    "symbol": ticker, "from": start, "to": end
                })
                records = data.get("historical", []) if isinstance(data, dict) else (data or [])
            else:
                interval_map = {"1h": "1hour", "15m": "15min", "5m": "5min"}
                iv = interval_map.get(interval, "1hour")
                data = self._get(f"historical-chart/{iv}", {
                    "symbol": ticker, "from": start, "to": end
                })
                records = data if isinstance(data, list) else []

            if not records:
                continue

            df = pd.DataFrame(records)
            if "date" not in df.columns or "close" not in df.columns:
                continue

            df["date"] = pd.to_datetime(df["date"])
            df.set_index("date", inplace=True)
            df.sort_index(inplace=True)
            frames[ticker] = df["adjClose"] if "adjClose" in df.columns else df["close"]

        if not frames:
            return pd.DataFrame()

        return pd.DataFrame(frames).loc[start:end]

    def get_latest_prices(self, tickers: list[str]) -> "pd.Series":
        import pandas as pd

        # quote endpoint werkt per ticker op gratis tier
        # batch per 5 om calls te sparen
        prices = {}
        for i in range(0, len(tickers), 5):
            batch = ",".join(tickers[i:i+5])
            data = self._get("quote", {"symbol": batch})
            if data and isinstance(data, list):
                for item in data:
                    if "price" in item:
                        prices[item["symbol"]] = item["price"]

        return pd.Series(prices, dtype=float)

    # ─── Fundamentals ─────────────────────────────────────────────

    def get_fundamentals(self, tickers: list[str]) -> dict[str, dict]:
        results: dict[str, dict] = {}
        for ticker in tickers:
            profile = self._get_profile(ticker)
            ratios = self._get_ratios(ticker)
            results[ticker] = {**profile, **ratios}
        return results

    def _get_profile(self, ticker: str) -> dict:
        data = self._get("profile", {"symbol": ticker})
        if not data or not isinstance(data, list):
            return {}
        p = data[0]
        return {
            "market_cap": p.get("mktCap"),
            "sector": p.get("sector"),
            "industry": p.get("industry"),
            "beta": p.get("beta"),
            "description": p.get("description", "")[:300],
            "employees": p.get("fullTimeEmployees"),
            "country": p.get("country"),
            "price": p.get("price"),
        }

    def _get_ratios(self, ticker: str) -> dict:
        data = self._get("ratios-ttm", {"symbol": ticker})
        if not data or not isinstance(data, list):
            return {}
        r = data[0]
        # stable/ API uses different key names than legacy v3
        return {
            "pe_ratio": r.get("peRatioTTM") or r.get("priceEarningsRatioTTM"),
            "pb_ratio": r.get("pbRatioTTM") or r.get("priceBookValueRatioTTM"),
            "ps_ratio": r.get("priceToSalesRatioTTM") or r.get("priceSalesRatioTTM"),
            "roe": r.get("returnOnEquityTTM") or r.get("roeAverageTTM"),
            "roa": r.get("returnOnAssetsTTM") or r.get("returnOnAssetsTTM"),
            "roic": r.get("returnOnCapitalEmployedTTM") or r.get("roicTTM"),
            "gross_margin": r.get("grossProfitMarginTTM"),
            "operating_margin": r.get("operatingProfitMarginTTM"),
            "net_margin": r.get("netProfitMarginTTM"),
            "debt_to_equity": r.get("debtEquityRatioTTM"),
            "current_ratio": r.get("currentRatioTTM"),
            "interest_coverage": r.get("interestCoverageTTM"),
            "free_cash_flow_yield": r.get("freeCashFlowPerShareTTM"),
            "dividend_yield": r.get("dividendYielTTM") or r.get("dividendYieldTTM"),
            "payout_ratio": r.get("payoutRatioTTM"),
            "revenue_growth": r.get("revenueGrowthTTM"),
            "earnings_growth": r.get("epsgrowthTTM") or r.get("epsGrowthTTM"),
        }

    # ─── Income Statement (voor Piotroski/Beneish) ────────────────

    def get_income_statement(self, ticker: str, limit: int = 5) -> list[dict]:
        data = self._get("income-statement", {"symbol": ticker, "limit": limit})
        return data if isinstance(data, list) else []

    def get_balance_sheet(self, ticker: str, limit: int = 5) -> list[dict]:
        data = self._get("balance-sheet-statement", {"symbol": ticker, "limit": limit})
        return data if isinstance(data, list) else []

    def get_cash_flow(self, ticker: str, limit: int = 5) -> list[dict]:
        data = self._get("cash-flow-statement", {"symbol": ticker, "limit": limit})
        return data if isinstance(data, list) else []

    # ─── Earnings ─────────────────────────────────────────────────

    def get_earnings_calendar(self, from_date: str, to_date: str) -> list[dict]:
        data = self._get("earnings-calendar", {"from": from_date, "to": to_date})
        return data if isinstance(data, list) else []

    def get_earnings_surprises(self, ticker: str, limit: int = 8) -> list[dict]:
        # earnings-surprises is niet beschikbaar op gratis tier — gebruik income statement als proxy
        data = self._get("income-statement", {"symbol": ticker, "limit": limit})
        return data if isinstance(data, list) else []

    # ─── Insider Transactions ─────────────────────────────────────

    def get_insider_transactions(self, ticker: str) -> list[dict]:
        # insider-trading is niet beschikbaar op gratis tier — valt terug op SEC EDGAR
        return []

    def get_insider_signal(self, ticker: str, lookback_days: int = 90) -> float:
        transactions = self.get_insider_transactions(ticker)
        if not transactions:
            return 0.0

        cutoff = (datetime.today() - timedelta(days=lookback_days)).date().isoformat()
        recent = [t for t in transactions if t.get("transactionDate", "") >= cutoff]

        buys = sum(t.get("securitiesTransacted", 0) for t in recent if t.get("acquistionOrDisposition") == "A")
        sells = sum(t.get("securitiesTransacted", 0) for t in recent if t.get("acquistionOrDisposition") == "D")
        total = buys + sells
        return (buys - sells) / total if total > 0 else 0.0

    # ─── Institutional Holdings (13F) ─────────────────────────────

    def get_institutional_holdings(self, ticker: str) -> dict[str, Any]:
        data = self._get("institutional-holder", {"symbol": ticker})
        if not data or not isinstance(data, list):
            return {}

        total_shares = sum(h.get("shares", 0) for h in data)
        total_value = sum(h.get("value", 0) for h in data)
        top_holders = sorted(data, key=lambda x: x.get("value", 0), reverse=True)[:10]

        return {
            "total_institutional_shares": total_shares,
            "total_institutional_value": total_value,
            "top_holders": top_holders,
            "holder_count": len(data),
        }

    # ─── Analyst Estimates ────────────────────────────────────────

    def get_analyst_estimates(self, ticker: str) -> dict[str, Any]:
        data = self._get("analyst-estimates", {"symbol": ticker, "limit": 4})
        if not data or not isinstance(data, list):
            return {}

        latest = data[0]
        return {
            "estimated_revenue_avg": latest.get("estimatedRevenueAvg"),
            "estimated_eps_avg": latest.get("estimatedEpsAvg"),
            "estimated_eps_high": latest.get("estimatedEpsHigh"),
            "estimated_eps_low": latest.get("estimatedEpsLow"),
            "number_analysts_eps": latest.get("numberAnalystEstimatedEps"),
            "date": latest.get("date"),
        }

    # ─── Short Interest ────────────────────────────────────────────

    def get_short_interest(self, ticker: str) -> dict[str, Any]:
        data = self._get("short-selling-activity", {"symbol": ticker})
        if not data or not isinstance(data, list):
            return {}
        latest = data[0]
        return {
            "short_interest": latest.get("shortInterest"),
            "short_percent_float": latest.get("shortPercentFloat"),
            "days_to_cover": latest.get("daysToCover"),
            "date": latest.get("date"),
        }

    # ─── Economic Data ────────────────────────────────────────────

    def get_economic_indicator(self, indicator: str) -> list[dict]:
        data = self._get("economic", {"name": indicator})
        return data if isinstance(data, list) else []

    # ─── Sector Performance ───────────────────────────────────────

    def get_sector_performance(self) -> list[dict]:
        data = self._get("sectors-performance")
        return data if isinstance(data, list) else []

    # ─── Screener ─────────────────────────────────────────────────

    def screen_stocks(
        self,
        market_cap_min: float = 2e9,
        volume_min: int = 500_000,
        country: str = "US",
        limit: int = 500,
    ) -> list[str]:
        data = self._get("stock-screener", {
            "marketCapMoreThan": int(market_cap_min),
            "volumeMoreThan": volume_min,
            "country": country,
            "limit": limit,
            "exchange": "NYSE,NASDAQ",
        })

        if not data:
            return []
        return [item["symbol"] for item in data if item.get("symbol")]
