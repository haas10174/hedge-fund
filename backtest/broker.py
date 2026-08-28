"""
Backtest broker — realistische order simulatie.

Features:
- Next-bar open fill (geen lookahead)
- Marktimpact model (square-root)
- Bid-ask spread simulatie
- Belgische TOB taks (0.35% per transactie)
- Commissie model (IBKR tiered)
- Partial fills bij laag volume
- Short selling blokkade (long-only by default)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestOrder:
    ticker: str
    side: str           # "buy" | "sell"
    target_weight: float
    urgency: str = "normal"
    submitted_bar: int = 0


@dataclass
class Fill:
    ticker: str
    side: str
    shares: int
    fill_price: float
    commission: float
    tob_tax: float
    slippage: float
    bar_index: int
    date: Any = None
    avg_cost_at_fill: float = 0.0    # kostprijs van de positie op moment van fill

    @property
    def total_cost(self) -> float:
        base = self.shares * self.fill_price
        if self.side == "buy":
            return base + self.commission + self.tob_tax + self.slippage
        else:
            return -(base - self.commission - self.tob_tax - abs(self.slippage))


@dataclass
class Position:
    ticker: str
    shares: int = 0
    avg_cost: float = 0.0
    realized_pnl: float = 0.0

    def update_buy(self, shares: int, price: float) -> None:
        total_cost = self.avg_cost * self.shares + price * shares
        self.shares += shares
        self.avg_cost = total_cost / self.shares if self.shares > 0 else 0.0

    def update_sell(self, shares: int, price: float) -> None:
        pnl = (price - self.avg_cost) * shares
        self.realized_pnl += pnl
        self.shares -= shares
        if self.shares < 0:
            self.shares = 0

    def market_value(self, price: float) -> float:
        return self.shares * price

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.avg_cost) * self.shares


class BacktestBroker:
    """
    Simuleert order executie op historische data.
    Orders worden ingediend op bar T, gefilled op bar T+1 open.
    """

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        commission_per_share: float = 0.005,    # IBKR tiered ~ $0.005/share
        min_commission: float = 1.0,
        tob_rate: float = 0.0035,               # Belgische TOB
        spread_bps: float = 5.0,                # 5 bps bid-ask spread
        market_impact_eta: float = 0.1,         # square-root impact coefficient
        allow_short: bool = False,
        max_position_pct: float = 0.08,
    ) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_rate = commission_per_share
        self.min_commission = min_commission
        self.tob_rate = tob_rate
        self.spread_bps = spread_bps / 10000
        self.impact_eta = market_impact_eta
        self.allow_short = allow_short
        self.max_position_pct = max_position_pct

        self.positions: dict[str, Position] = {}
        self.pending_orders: list[BacktestOrder] = []
        self.fills: list[Fill] = []
        self.nav_history: list[float] = []
        self.cash_history: list[float] = []
        self.nav_dates: list[Any] = []

    # ─── Order indiening ──────────────────────────────────────────

    def submit_target_weights(
        self,
        target_weights: dict[str, float],
        current_prices: pd.Series,
        bar_index: int,
    ) -> None:
        """
        Converteert doel-gewichten naar orders.
        Worden gefilled op de volgende bar.
        """
        nav = self.get_nav(current_prices)
        current_weights = self.get_weights(current_prices, nav)

        self.pending_orders.clear()

        for ticker, target_w in target_weights.items():
            if ticker not in current_prices.index:
                continue
            current_w = current_weights.get(ticker, 0.0)
            delta = target_w - current_w

            # Minimum trade filter
            if abs(delta * nav) < 200:  # < $200 niet de moeite
                continue

            side = "buy" if delta > 0 else "sell"
            self.pending_orders.append(BacktestOrder(
                ticker=ticker,
                side=side,
                target_weight=target_w,
                submitted_bar=bar_index,
            ))

    # ─── Fill uitvoering ──────────────────────────────────────────

    def process_fills(
        self,
        bar: "Bar",
        adv: pd.Series | None = None,
    ) -> list[Fill]:
        """
        Verwerkt pending orders op de huidige bar (next-bar open fill).
        Geeft lijst van fills terug.
        """
        from backtest.data_feed import Bar

        executed: list[Fill] = []
        nav = self.get_nav(bar.close)

        for order in list(self.pending_orders):
            ticker = order.ticker
            if ticker not in bar.open.index:
                continue

            fill_price_base = bar.open.get(ticker, np.nan)
            bar_high = bar.high.get(ticker, np.nan)
            bar_low = bar.low.get(ticker, np.nan)
            if pd.isna(fill_price_base) or fill_price_base <= 0:
                continue
            if pd.isna(bar_high) or pd.isna(bar_low):
                continue    # geen betrouwbare bar -> deze dag niet handelen

            # Target shares berekenen
            target_value = order.target_weight * nav
            current_shares = self.positions.get(ticker, Position(ticker)).shares
            current_value = current_shares * fill_price_base
            delta_value = target_value - current_value
            if pd.isna(delta_value) or pd.isna(target_value):
                continue
            shares = int(abs(delta_value) / fill_price_base)

            if shares == 0:
                continue

            # Long-only check
            if not self.allow_short and order.side == "sell":
                shares = min(shares, current_shares)
                if shares == 0:
                    continue

            # Marktimpact berekenen
            ticker_adv = float(adv[ticker]) if adv is not None and ticker in adv.index else 1_000_000
            order_value = shares * fill_price_base
            impact = self._market_impact(order_value, ticker_adv, fill_price_base)

            # Bid-ask spread
            spread_cost = fill_price_base * self.spread_bps

            # Fill prijs met impact en spread
            if order.side == "buy":
                fill_price = fill_price_base + spread_cost / 2 + impact
            else:
                fill_price = fill_price_base - spread_cost / 2 - impact

            # Prijs clamp: moet binnen high/low bar vallen
            fill_price = max(float(bar_low), min(float(bar_high), fill_price))

            # Commissie (IBKR tiered)
            commission = max(self.min_commission, shares * self.commission_rate)

            # TOB taks
            tob = shares * fill_price * self.tob_rate

            # Cash update
            gross = shares * fill_price
            total_cost = gross + commission + tob

            avg_cost_before = self.positions.get(ticker, Position(ticker)).avg_cost

            if order.side == "buy":
                if self.cash < total_cost:
                    shares = int(self.cash / (fill_price * (1 + self.tob_rate) + self.commission_rate))
                    if shares == 0:
                        continue
                    gross = shares * fill_price
                    commission = max(self.min_commission, shares * self.commission_rate)
                    tob = shares * fill_price * self.tob_rate
                    total_cost = gross + commission + tob
                self.cash -= total_cost
                self._update_position(ticker, "buy", shares, fill_price)
            else:
                self.cash += gross - commission - tob
                self._update_position(ticker, "sell", shares, fill_price)

            fill = Fill(
                ticker=ticker,
                side=order.side,
                shares=shares,
                fill_price=fill_price,
                commission=commission,
                tob_tax=tob,
                slippage=impact * shares,
                bar_index=bar.bar_index,
                date=bar.date,
                avg_cost_at_fill=avg_cost_before,
            )
            self.fills.append(fill)
            executed.append(fill)

        self.pending_orders.clear()
        self.nav_history.append(self.get_nav(bar.close))
        self.cash_history.append(self.cash)
        self.nav_dates.append(bar.date)

        return executed

    # ─── Portfolio metrics ────────────────────────────────────────

    def get_nav(self, prices: pd.Series) -> float:
        equity = 0.0
        for ticker, pos in self.positions.items():
            price = prices.get(ticker, np.nan)
            if pd.isna(price) or price <= 0:
                price = pos.avg_cost      # laatst bekende waardering
            equity += pos.shares * float(price)
        return self.cash + equity

    def get_weights(self, prices: pd.Series, nav: float | None = None) -> dict[str, float]:
        if nav is None:
            nav = self.get_nav(prices)
        if nav <= 0:
            return {}
        weights = {}
        for ticker, pos in self.positions.items():
            if pos.shares <= 0:
                continue
            price = prices.get(ticker, np.nan)
            if pd.isna(price) or price <= 0:
                price = pos.avg_cost
            weights[ticker] = pos.shares * float(price) / nav
        return weights

    def get_positions_df(self, prices: pd.Series) -> pd.DataFrame:
        rows = []
        for ticker, pos in self.positions.items():
            if pos.shares > 0:
                price = prices.get(ticker, pos.avg_cost)
                rows.append({
                    "ticker": ticker,
                    "shares": pos.shares,
                    "avg_cost": round(pos.avg_cost, 4),
                    "current_price": round(float(price), 4),
                    "market_value": round(pos.market_value(float(price)), 2),
                    "unrealized_pnl": round(pos.unrealized_pnl(float(price)), 2),
                    "realized_pnl": round(pos.realized_pnl, 2),
                })
        return pd.DataFrame(rows)

    def total_commission_paid(self) -> float:
        return sum(f.commission for f in self.fills)

    def total_tob_paid(self) -> float:
        return sum(f.tob_tax for f in self.fills)

    def total_slippage(self) -> float:
        return sum(f.slippage for f in self.fills)

    def get_nav_series(self, since: Any = None) -> pd.Series:
        """
        NAV-tijdreeks geïndexeerd op datum. `since` knipt de warmup-periode
        eraf: NAV die vlak ligt omdat er nog niet gehandeld werd, verlaagt
        anders kunstmatig de gemeten volatiliteit.
        """
        if self.nav_dates and len(self.nav_dates) == len(self.nav_history):
            series = pd.Series(self.nav_history, index=pd.DatetimeIndex(self.nav_dates))
        else:
            series = pd.Series(self.nav_history)
        if since is not None and isinstance(series.index, pd.DatetimeIndex):
            series = series.loc[series.index >= pd.Timestamp(since)]
        return series

    # ─── Intern ───────────────────────────────────────────────────

    def _update_position(self, ticker: str, side: str, shares: int, price: float) -> None:
        if ticker not in self.positions:
            self.positions[ticker] = Position(ticker)
        pos = self.positions[ticker]
        if side == "buy":
            pos.update_buy(shares, price)
        else:
            pos.update_sell(shares, price)

    def _market_impact(self, order_value: float, adv: float, price: float) -> float:
        """Square-root market impact model."""
        participation = order_value / max(adv, 1)
        sigma = price * 0.02  # 2% daily vol assumption
        return self.impact_eta * sigma * np.sqrt(participation)
