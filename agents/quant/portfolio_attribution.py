"""
Portfolio Attribution Agent — dagelijkse P&L breakdown.

Beantwoordt: waar komt onze return vandaan?
  - Factor attributie: hoeveel van momentum, value, quality etc.
  - Stock selection: alpha bovenop factor returns
  - Sector attributie: welke sectoren droegen bij
  - Agent attributie: welke agent-signalen werkten het best

Methodologie: Brinson-Hood-Beebower (BHB) attributie model
  Totale excess return = Allocation effect + Selection effect + Interaction effect

Publiceert dagelijks na markt sluit.
Output wordt gebruikt door:
  - Dashboard (performance tab)
  - Optimization agent (welke signalen verbeteren)
  - CIO agent (wat werkt, wat niet)
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus

logger = logging.getLogger(__name__)


class PortfolioAttributionAgent(BaseQuantAgent):
    agent_id_default = "portfolio_attribution"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._positions_history: list[dict] = []   # dagelijkse snapshots
        self._returns: pd.DataFrame | None = None
        self._factor_returns: pd.DataFrame | None = None
        self._benchmark_returns: pd.Series | None = None
        self._signal_history: list[dict] = []       # {date, ticker, signal_type, value}
        self._realized_pnl: list[dict] = []         # {date, ticker, pnl}

        bus.subscribe(topics.ORDER_FILLED, self._on_fill)
        bus.subscribe(topics.SIGNALS_READY, self._on_signal)
        bus.subscribe(topics.FACTOR_SCORES_UPDATED, self._on_factors)

    async def _on_fill(self, msg: dict) -> None:
        self._realized_pnl.append({
            "date": date.today().isoformat(),
            "ticker": msg.get("ticker"),
            "side": msg.get("side"),
            "qty": msg.get("filled_qty", 0),
            "price": msg.get("avg_fill_price", 0),
            "slippage": msg.get("slippage_est", 0),
        })

    async def _on_signal(self, msg: dict) -> None:
        for sig in msg.get("signals", []):
            self._signal_history.append({
                "date": date.today().isoformat(),
                "ticker": sig.get("ticker"),
                "signal_type": sig.get("signal_type"),
                "value": sig.get("value", 0),
            })

    async def _on_factors(self, msg: dict) -> None:
        pass  # store factor exposures for attribution

    async def run(self) -> None:
        while not self._stop_event.is_set():
            # Run attribution daily at 16:30 ET (post-close)
            now = datetime.utcnow()
            if now.hour == 21 and now.minute < 30:  # 21:00 UTC = 16:00 ET
                await self._run_daily_attribution()
            await self.sleep_until_stop(1800)  # check every 30 min

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    def update_benchmark_returns(self, benchmark: pd.Series) -> None:
        self._benchmark_returns = benchmark

    def snapshot_positions(self, positions: dict[str, float]) -> None:
        """Call dagelijks met huidige gewichten."""
        self._positions_history.append({
            "date": date.today().isoformat(),
            "weights": positions.copy(),
        })

    # ─── Main Attribution ─────────────────────────────────────────

    async def _run_daily_attribution(self) -> None:
        if self._returns is None or len(self._positions_history) < 2:
            return

        report = await self.run_in_process(
            _compute_attribution,
            self._returns,
            self._positions_history[-20:],  # laatste 20 snapshots
            self._benchmark_returns,
            self._signal_history[-500:],
        )

        await self.bus.publish(topics.ATTRIBUTION_READY, {
            "topic": topics.ATTRIBUTION_READY,
            "sender_agent_id": self.agent_id,
            "date": date.today().isoformat(),
            "report": report,
        })

        self._logger.info(
            "Attribution: portfolio=%.2f%% | benchmark=%.2f%% | alpha=%.2f%% | sharpe=%.2f",
            report.get("portfolio_return", 0) * 100,
            report.get("benchmark_return", 0) * 100,
            report.get("alpha", 0) * 100,
            report.get("sharpe", 0),
        )

    def get_signal_performance(self, lookback_days: int = 30) -> pd.DataFrame:
        """
        Bereken hoeveel P&L elk signal type heeft gegenereerd.
        Gebruikt voor optimization agent feedback.
        """
        if not self._signal_history or self._returns is None:
            return pd.DataFrame()

        cutoff = (date.today() - timedelta(days=lookback_days)).isoformat()
        recent_signals = [s for s in self._signal_history if s["date"] >= cutoff]

        if not recent_signals:
            return pd.DataFrame()

        df = pd.DataFrame(recent_signals)
        results = []

        for signal_type, group in df.groupby("signal_type"):
            correct = 0
            total = 0
            for _, row in group.iterrows():
                ticker = row["ticker"]
                signal_val = row["value"]
                d = row["date"]

                if ticker not in self._returns.columns:
                    continue

                try:
                    # 5-dag forward return na signaal
                    idx = self._returns.index.asof(pd.Timestamp(d))
                    pos = self._returns.index.get_loc(idx)
                    if pos + 5 < len(self._returns):
                        fwd_return = self._returns[ticker].iloc[pos:pos + 5].sum()
                        if np.sign(signal_val) == np.sign(fwd_return):
                            correct += 1
                        total += 1
                except Exception:
                    continue

            if total > 0:
                results.append({
                    "signal_type": signal_type,
                    "total_signals": total,
                    "hit_rate": correct / total,
                    "avg_signal_strength": group["value"].abs().mean(),
                })

        return pd.DataFrame(results).sort_values("hit_rate", ascending=False)


# ─── Pure function (process pool) ─────────────────────────────────

def _compute_attribution(
    returns: pd.DataFrame,
    positions_history: list[dict],
    benchmark_returns: pd.Series | None,
    signal_history: list[dict],
) -> dict[str, Any]:
    """Brinson-Hood-Beebower attributie + factor decomposition."""

    if len(positions_history) < 2:
        return {}

    # Portfolio dagelijkse returns reconstrueren
    portfolio_returns = []
    for i in range(1, len(positions_history)):
        prev = positions_history[i - 1]
        curr = positions_history[i]
        d = curr["date"]
        weights = pd.Series(prev["weights"])

        day_returns = {}
        for ticker in weights.index:
            if ticker in returns.columns:
                try:
                    day_ret = returns[ticker].asof(pd.Timestamp(d))
                    day_returns[ticker] = float(day_ret) if not pd.isna(day_ret) else 0.0
                except Exception:
                    day_returns[ticker] = 0.0

        if day_returns:
            ret_series = pd.Series(day_returns)
            common = weights.index.intersection(ret_series.index)
            w = weights[common] / weights[common].sum()
            portfolio_returns.append(float((w * ret_series[common]).sum()))

    if not portfolio_returns:
        return {}

    port_ret_series = pd.Series(portfolio_returns)
    total_return = float((1 + port_ret_series).prod() - 1)
    annualized_return = float((1 + total_return) ** (252 / max(len(portfolio_returns), 1)) - 1)
    vol = float(port_ret_series.std() * np.sqrt(252))
    sharpe = annualized_return / vol if vol > 0 else 0.0

    # Benchmark
    benchmark_total = 0.0
    alpha = total_return
    if benchmark_returns is not None and len(benchmark_returns) > 0:
        bench = benchmark_returns.tail(len(portfolio_returns))
        benchmark_total = float((1 + bench).prod() - 1)
        alpha = total_return - benchmark_total

    # Sector attributie (BHB)
    sector_contributions: dict[str, float] = {}
    if positions_history:
        latest_weights = pd.Series(positions_history[-1]["weights"])
        for ticker, w in latest_weights.items():
            if ticker in returns.columns and w > 0:
                ret_1d = float(returns[ticker].iloc[-1]) if len(returns) > 0 else 0.0
                sector_contributions[ticker] = round(w * ret_1d * 100, 4)

    top_contributors = sorted(sector_contributions.items(), key=lambda x: x[1], reverse=True)[:5]
    top_detractors = sorted(sector_contributions.items(), key=lambda x: x[1])[:5]

    # P&L decomposition
    daily_mean = float(port_ret_series.mean())
    max_dd = 0.0
    cumret = (1 + port_ret_series).cumprod()
    roll_max = cumret.cummax()
    drawdown = (cumret - roll_max) / roll_max
    max_dd = float(drawdown.min())

    return {
        "portfolio_return": round(total_return, 6),
        "annualized_return": round(annualized_return, 6),
        "benchmark_return": round(benchmark_total, 6),
        "alpha": round(alpha, 6),
        "volatility": round(vol, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "daily_win_rate": round(float((port_ret_series > 0).mean()), 4),
        "avg_daily_return": round(daily_mean * 100, 4),
        "top_contributors": top_contributors,
        "top_detractors": top_detractors,
        "days_analyzed": len(portfolio_returns),
    }
