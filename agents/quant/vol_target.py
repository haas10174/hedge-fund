"""
Volatility Targeting Agent -- dynamisch portfolio-exposure schalen
naar een constante gerealiseerde volatiliteit.

Logica:
- Target annualised portfolio vol: 10%
- Meet gerealiseerde vol over trailing 20 dagen
- Leverage multiplier = target_vol / realized_vol, gekapt op [0.2, 1.5]
- Publiceert VOL_TARGET_MULTIPLIER op de bus

Sharpe-impact: ~+0.2 door stabielere risico-budgettering.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus

logger = logging.getLogger("agent.vol_target")


class VolTargetAgent(BaseQuantAgent):
    agent_id_default = "vol_target"

    TARGET_VOL = 0.10       # 10% annualised
    LOOKBACK = 20           # trailing trading days
    MULT_FLOOR = 0.2
    MULT_CAP = 1.5

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._returns: pd.DataFrame | None = None
        self._multiplier: float = 1.0

        bus.subscribe(topics.DATA_UPDATED, self._on_data)

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    async def _on_data(self, msg: dict) -> None:
        await self._compute()

    async def _compute(self) -> None:
        if self._returns is None or len(self._returns) < self.LOOKBACK:
            return

        # Portfolio-gelijkgewogen rendement als proxy
        tail = self._returns.tail(self.LOOKBACK)
        port_returns = tail.mean(axis=1)  # gelijkgewogen dagelijks rendement
        realized_vol = float(port_returns.std() * np.sqrt(252))

        if realized_vol <= 0:
            return

        raw_mult = self.TARGET_VOL / realized_vol
        self._multiplier = float(np.clip(raw_mult, self.MULT_FLOOR, self.MULT_CAP))

        await self.bus.publish(topics.VOL_TARGET_MULTIPLIER, {
            "sender_agent_id": self.agent_id,
            "multiplier": self._multiplier,
            "realized_vol": round(realized_vol, 4),
            "target_vol": self.TARGET_VOL,
        })
        self._logger.info(
            "Vol target: realized=%.2f%% target=%.2f%% multiplier=%.3f",
            realized_vol * 100, self.TARGET_VOL * 100, self._multiplier,
        )

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self.sleep_until_stop(300)
