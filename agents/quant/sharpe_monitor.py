"""
Sharpe Monitor Agent -- continue tracking van rolling Sharpe richting 1.0 target.

Functionaliteit:
- Tracked rolling 60-day Sharpe ratio
- Logt elke data cyclus
- Sharpe < 0.5: publiceert warning, verhoogt vol-target striktheid
- Sharpe < 0: publiceert RISK_BREACH met severity="reduce" (50% exposure cut)
- Tracked daily P&L, cumulative return, max drawdown
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus

logger = logging.getLogger("agent.sharpe_monitor")


class SharpeMonitorAgent(BaseQuantAgent):
    agent_id_default = "sharpe_monitor"

    ROLLING_WINDOW = 60  # trading days
    SHARPE_WARNING_THRESHOLD = 0.5
    SHARPE_CRITICAL_THRESHOLD = 0.0

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._returns: pd.DataFrame | None = None
        self._portfolio_returns: list[float] = []
        self._cumulative_return: float = 0.0
        self._peak_cumulative: float = 0.0
        self._max_drawdown: float = 0.0
        self._last_sharpe: float = 0.0

        bus.subscribe(topics.DATA_UPDATED, self._on_data)
        bus.subscribe(topics.ORDER_FILLED, self._on_order_filled)

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    async def _on_order_filled(self, msg: dict) -> None:
        # Tracking van order fills voor P&L (informatief)
        pass

    async def _on_data(self, msg: dict) -> None:
        await self._compute()

    async def _compute(self) -> None:
        if self._returns is None or len(self._returns) < self.ROLLING_WINDOW:
            return

        # Gebruik gelijkgewogen portfolio rendement als proxy
        tail = self._returns.tail(self.ROLLING_WINDOW)
        port_daily = tail.mean(axis=1)

        # Rolling Sharpe (annualised)
        mean_ret = float(port_daily.mean())
        std_ret = float(port_daily.std())
        if std_ret > 0:
            self._last_sharpe = (mean_ret / std_ret) * np.sqrt(252)
        else:
            self._last_sharpe = 0.0

        # Cumulative return en drawdown tracking
        cum = float((1 + port_daily).prod() - 1)
        self._cumulative_return = cum
        if cum > self._peak_cumulative:
            self._peak_cumulative = cum
        if self._peak_cumulative > 0:
            dd = (self._peak_cumulative - cum) / (1 + self._peak_cumulative)
            if dd > self._max_drawdown:
                self._max_drawdown = dd

        self._logger.info(
            "Sharpe monitor: rolling_60d=%.3f cumret=%.2f%% maxDD=%.2f%%",
            self._last_sharpe,
            self._cumulative_return * 100,
            self._max_drawdown * 100,
        )

        # Sharpe warnings
        if self._last_sharpe < self.SHARPE_CRITICAL_THRESHOLD:
            self._logger.warning(
                "CRITICAL: Sharpe %.3f < 0 -- publishing RISK_BREACH reduce",
                self._last_sharpe,
            )
            await self.bus.publish(topics.RISK_BREACH, {
                "sender_agent_id": self.agent_id,
                "severity": "reduce",
                "reason": "Rolling 60d Sharpe below zero: %.3f" % self._last_sharpe,
                "sharpe": self._last_sharpe,
                "max_drawdown": self._max_drawdown,
            })
        elif self._last_sharpe < self.SHARPE_WARNING_THRESHOLD:
            self._logger.warning(
                "WARNING: Sharpe %.3f < 0.5 -- publishing SHARPE_WARNING",
                self._last_sharpe,
            )
            await self.bus.publish(topics.SHARPE_WARNING, {
                "sender_agent_id": self.agent_id,
                "sharpe": self._last_sharpe,
                "cumulative_return": self._cumulative_return,
                "max_drawdown": self._max_drawdown,
            })

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self.sleep_until_stop(300)
