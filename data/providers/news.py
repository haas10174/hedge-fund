"""News data provider — NewsAPI + RSS aggregator."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)


class NewsProvider:
    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key
        self._client = None
        if api_key:
            try:
                from newsapi import NewsApiClient
                self._client = NewsApiClient(api_key=api_key)
            except ImportError:
                logger.warning("newsapi-python not installed")

    def get_articles_for_ticker(
        self, ticker: str, company_name: str = "", lookback_hours: int = 24
    ) -> list[dict[str, Any]]:
        if not self._client:
            return []

        from_dt = (datetime.utcnow() - timedelta(hours=lookback_hours)).strftime("%Y-%m-%dT%H:%M:%S")
        query = company_name or ticker

        try:
            resp = self._client.get_everything(
                q=f'"{query}"',
                language="en",
                sort_by="publishedAt",
                from_param=from_dt,
                page_size=10,
            )
            articles = resp.get("articles", [])
            return [
                {
                    "ticker": ticker,
                    "title": a.get("title", ""),
                    "description": a.get("description", ""),
                    "text": f"{a.get('title','')} {a.get('description','')}",
                    "source": a.get("source", {}).get("name", ""),
                    "published_at": a.get("publishedAt", ""),
                    "url": a.get("url", ""),
                }
                for a in articles
            ]
        except Exception as e:
            logger.warning("NewsAPI failed for %s: %s", ticker, e)
            return []

    def get_market_headlines(self) -> list[dict[str, Any]]:
        if not self._client:
            return []
        try:
            resp = self._client.get_top_headlines(category="business", language="en", page_size=20)
            return resp.get("articles", [])
        except Exception as e:
            logger.warning("NewsAPI headlines failed: %s", e)
            return []
