"""Alpaca broker client — paper and live trading."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class AlpacaBroker:
    def __init__(self, api_key: str, secret_key: str, base_url: str) -> None:
        self._api_key = api_key
        self._secret_key = secret_key
        self._base_url = base_url
        self._client = None
        self._trading_client = None

    async def connect(self) -> None:
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.trading.enums import OrderSide as AlpacaSide, TimeInForce
            from alpaca.data.historical import StockHistoricalDataClient

            paper = "paper" in self._base_url
            self._trading_client = TradingClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
                paper=paper,
            )
            self._data_client = StockHistoricalDataClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
            )
            logger.info("Alpaca connected (paper=%s)", paper)
        except Exception as e:
            logger.error("Alpaca connection failed: %s", e)

    async def submit_order(
        self,
        ticker: str,
        side: str,
        qty: int,
        order_type: str = "limit",
        limit_price: float | None = None,
        time_in_force: str = "day",
    ) -> str:
        from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce, OrderType

        side_enum = OrderSide.BUY if side == "buy" else OrderSide.SELL
        tif = TimeInForce.DAY

        if order_type == "market" or limit_price is None:
            req = MarketOrderRequest(
                symbol=ticker,
                qty=qty,
                side=side_enum,
                time_in_force=tif,
            )
        else:
            req = LimitOrderRequest(
                symbol=ticker,
                qty=qty,
                side=side_enum,
                time_in_force=tif,
                limit_price=round(limit_price, 2),
            )

        order = self._trading_client.submit_order(req)
        logger.info("Order submitted: %s %s x%d → %s", side.upper(), ticker, qty, order.id)
        return str(order.id)

    async def cancel_order(self, order_id: str) -> None:
        self._trading_client.cancel_order_by_id(order_id)

    async def get_positions(self) -> list[dict[str, Any]]:
        positions = self._trading_client.get_all_positions()
        return [
            {
                "ticker": p.symbol,
                "qty": float(p.qty),
                "market_value": float(p.market_value),
                "avg_cost": float(p.avg_entry_price),
                "unrealized_pnl": float(p.unrealized_pl),
                "weight": 0.0,  # filled by ledger
            }
            for p in positions
        ]

    async def get_account(self) -> dict[str, Any]:
        acct = self._trading_client.get_account()
        return {
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "portfolio_value": float(acct.portfolio_value),
        }

    async def get_news(self, tickers: list[str], limit: int = 5) -> dict[str, list[dict]]:
        """Haal nieuws op via Alpaca News API — real-time, direct van wire services."""
        try:
            from alpaca.data.historical.news import NewsClient
            from alpaca.data.requests import NewsRequest
            from datetime import datetime, timedelta

            if not hasattr(self, "_news_client"):
                self._news_client = NewsClient(
                    api_key=self._api_key,
                    secret_key=self._secret_key,
                )

            req = NewsRequest(
                symbols=",".join(tickers),
                limit=min(limit * len(tickers), 50),
                start=datetime.utcnow() - timedelta(hours=24),
                sort="desc",
            )
            response = self._news_client.get_news(req)
            articles_by_ticker: dict[str, list[dict]] = {t: [] for t in tickers}

            # NewsSet geeft tuples terug: ('data', {'news': [...]})
            raw_list = []
            for item in response:
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "data":
                    raw_list.extend(item[1].get("news", []))

            for article in raw_list:
                art = {
                    "title":        article.headline,
                    "description":  article.summary or "",
                    "source":       article.source or "alpaca",
                    "published_at": str(article.created_at),
                    "url":          article.url or "",
                }
                for sym in (article.symbols or []):
                    if sym in articles_by_ticker:
                        if len(articles_by_ticker[sym]) < limit:
                            articles_by_ticker[sym].append(art)

            return articles_by_ticker
        except Exception as e:
            logger.warning("Alpaca nieuws fout: %s", e)
            return {}

    async def get_latest_bar(self, ticker: str) -> dict[str, Any] | None:
        try:
            from alpaca.data.requests import StockLatestBarRequest
            req = StockLatestBarRequest(symbol_or_symbols=ticker)
            bars = self._data_client.get_stock_latest_bar(req)
            bar = bars.get(ticker)
            if bar:
                return {"open": bar.open, "high": bar.high, "low": bar.low, "close": bar.close, "volume": bar.volume}
        except Exception as e:
            logger.warning("Latest bar failed for %s: %s", ticker, e)
        return None


class PaperSimulator:
    """Zero-infra paper trading simulator for development/testing."""

    def __init__(self, initial_equity: float = 100_000.0) -> None:
        self._equity = initial_equity
        self._positions: dict[str, dict] = {}
        self._order_counter = 0
        self._prices: dict[str, float] = {}

    async def connect(self) -> None:
        logger.info("PaperSimulator connected (equity=$%.0f)", self._equity)

    def set_prices(self, prices: dict[str, float]) -> None:
        self._prices = prices

    async def submit_order(
        self,
        ticker: str,
        side: str,
        qty: int,
        order_type: str = "market",
        limit_price: float | None = None,
        time_in_force: str = "day",
    ) -> str:
        self._order_counter += 1
        price = self._prices.get(ticker, limit_price or 100.0)
        cost = price * qty * (1.0035 if side == "buy" else 0.9965)  # include TOB + spread

        if side == "buy":
            if ticker not in self._positions:
                self._positions[ticker] = {"qty": 0, "avg_cost": 0}
            pos = self._positions[ticker]
            total_cost = pos["avg_cost"] * pos["qty"] + price * qty
            pos["qty"] += qty
            pos["avg_cost"] = total_cost / pos["qty"] if pos["qty"] > 0 else 0
            self._equity -= cost
        else:
            if ticker in self._positions:
                self._positions[ticker]["qty"] = max(0, self._positions[ticker]["qty"] - qty)
                self._equity += price * qty * 0.9965

        logger.info("PAPER: %s %s x%d @ $%.2f", side.upper(), ticker, qty, price)
        return f"SIM-{self._order_counter:06d}"

    async def cancel_order(self, order_id: str) -> None:
        pass

    async def get_positions(self) -> list[dict]:
        return [
            {"ticker": t, "qty": float(p["qty"]), "market_value": p["qty"] * self._prices.get(t, 0), "avg_cost": p["avg_cost"], "unrealized_pnl": 0.0, "weight": 0.0}
            for t, p in self._positions.items() if p["qty"] > 0
        ]

    async def get_account(self) -> dict:
        portfolio_value = sum(p["qty"] * self._prices.get(t, 0) for t, p in self._positions.items())
        return {
            "equity": self._equity + portfolio_value,
            "cash": self._equity,
            "buying_power": self._equity,
            "portfolio_value": self._equity + portfolio_value,
        }

    async def get_latest_bar(self, ticker: str) -> dict | None:
        p = self._prices.get(ticker)
        return {"open": p, "high": p, "low": p, "close": p, "volume": 1_000_000} if p else None
