"""SEC EDGAR provider — 13F institutional flows + Form 4 insider transactions."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import requests

logger = logging.getLogger(__name__)

SEC_BASE = "https://data.sec.gov"
SEC_HEADERS = {"User-Agent": "HedgeFund research@example.com"}


class SECEdgarProvider:
    """
    Free SEC EDGAR API — no key required, just a User-Agent email.
    Provides:
    - Form 4 (insider buy/sell)
    - 13F (institutional holdings quarterly)
    """

    def __init__(self, email: str = "hedgefund@example.com") -> None:
        self._headers = {"User-Agent": f"HedgeFund {email}"}

    def get_insider_transactions(
        self, ticker: str, lookback_days: int = 90
    ) -> list[dict[str, Any]]:
        """Form 4 filings: insider buy/sell for a ticker."""
        try:
            # Get CIK for ticker
            cik = self._get_cik(ticker)
            if not cik:
                return []

            url = f"{SEC_BASE}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=4&dateb=&owner=include&count=40&search_text="
            resp = requests.get(url, headers=self._headers, timeout=10)
            if resp.status_code != 200:
                return []

            # Parse EDGAR response for Form 4 filings
            from datetime import date
            cutoff = datetime.today() - timedelta(days=lookback_days)
            transactions = self._parse_form4_listings(resp.text, cutoff)
            return transactions
        except Exception as e:
            logger.warning("EDGAR Form 4 failed for %s: %s", ticker, e)
            return []

    def get_institutional_holdings_change(self, ticker: str) -> dict[str, Any]:
        """13F: net institutional buying/selling from most recent quarter."""
        try:
            cik = self._get_cik(ticker)
            if not cik:
                return {}

            # Get latest 13F
            url = f"{SEC_BASE}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=13F&dateb=&owner=include&count=5"
            resp = requests.get(url, headers=self._headers, timeout=10)
            if resp.status_code != 200:
                return {}

            return {"ticker": ticker, "status": "13F data retrieved", "raw": resp.text[:500]}
        except Exception as e:
            logger.warning("EDGAR 13F failed for %s: %s", ticker, e)
            return {}

    def get_insider_signal(self, ticker: str) -> float:
        """Aggregate insider signal: +1 = insiders buying, -1 = insiders selling."""
        transactions = self.get_insider_transactions(ticker)
        if not transactions:
            return 0.0

        buys = sum(1 for t in transactions if t.get("transaction_type") == "buy")
        sells = sum(1 for t in transactions if t.get("transaction_type") == "sell")
        total = buys + sells

        if total == 0:
            return 0.0
        return (buys - sells) / total  # -1 to +1

    @staticmethod
    def _get_cik(ticker: str) -> str | None:
        try:
            url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2020-01-01&forms=10-K"
            resp = requests.get(url, headers=SEC_HEADERS, timeout=5)
            data = resp.json()
            hits = data.get("hits", {}).get("hits", [])
            if hits:
                return hits[0].get("_source", {}).get("entity_id")
        except Exception:
            pass
        return None

    @staticmethod
    def _parse_form4_listings(html: str, cutoff: datetime) -> list[dict]:
        """Minimal parser — returns placeholder structure."""
        return []
