"""Pairs Trading Agent — cointegration screening + Ornstein-Uhlenbeck z-score signals."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import adfuller, coint

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SignalPayload, SignalsReadyMessage


class PairsTradingAgent(BaseQuantAgent):
    agent_id_default = "pairs_trading"

    OU_ENTRY_Z = 2.0     # enter when spread z-score > 2
    OU_EXIT_Z = 0.5      # exit when spread z-score < 0.5
    MAX_PAIRS = 20

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._prices: pd.DataFrame | None = None
        self._active_pairs: list[tuple[str, str, float]] = []  # (A, B, hedge_ratio)
        self._pair_spreads: dict[tuple[str, str], pd.Series] = {}
        bus.subscribe(topics.DATA_UPDATED, self._on_data)

    async def _on_data(self, msg: dict) -> None:
        if self._prices is not None and len(self._prices) >= 120:
            await self._screen_pairs()
            await self._generate_signals()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._prices is not None and len(self._prices) >= 120:
                # Re-screen pairs weekly
                await self._screen_pairs()
                await self._generate_signals()
            await self.sleep_until_stop(3600)

    def update_prices(self, prices: pd.DataFrame) -> None:
        self._prices = prices

    async def _screen_pairs(self) -> None:
        prices = self._prices.tail(252).dropna(axis=1)
        tickers = prices.columns.tolist()

        cointegrated: list[tuple[str, str, float, float]] = []

        # Test all pairs (expensive — limit to max 50 stocks)
        candidates = tickers[:50]
        for a, b in itertools.combinations(candidates, 2):
            try:
                score, pval, _ = coint(prices[a], prices[b])
                if pval < 0.05:
                    # Estimate hedge ratio via OLS
                    model = OLS(prices[a], prices[b]).fit()
                    hedge_ratio = model.params[0]
                    cointegrated.append((a, b, hedge_ratio, pval))
            except Exception:
                continue

        # Sort by p-value, take top pairs
        cointegrated.sort(key=lambda x: x[3])
        self._active_pairs = [(a, b, hr) for a, b, hr, _ in cointegrated[:self.MAX_PAIRS]]
        self._logger.info("Screened %d cointegrated pairs", len(self._active_pairs))

        # Compute spreads
        for a, b, hedge_ratio in self._active_pairs:
            spread = prices[a] - hedge_ratio * prices[b]
            self._pair_spreads[(a, b)] = spread

    async def _generate_signals(self) -> None:
        signals: list[SignalPayload] = []

        for a, b, hedge_ratio in self._active_pairs:
            spread = self._pair_spreads.get((a, b))
            if spread is None or len(spread) < 20:
                continue

            z_score = self._ou_zscore(spread)

            if abs(z_score) > self.OU_ENTRY_Z:
                # Spread too wide: buy undervalued, sell overvalued
                direction = -np.sign(z_score)  # negative z -> spread below mean -> buy A, sell B

                signals.append(SignalPayload(
                    ticker=a,
                    signal_type="pairs",
                    value=float(direction),
                    confidence=min(abs(z_score) / 3, 1.0),
                    rationale=f"Pairs z={z_score:.2f} vs {b} (hedge={hedge_ratio:.3f})",
                    metadata={"pair": b, "hedge_ratio": hedge_ratio, "z_score": z_score},
                ))
                signals.append(SignalPayload(
                    ticker=b,
                    signal_type="pairs",
                    value=float(-direction),
                    confidence=min(abs(z_score) / 3, 1.0),
                    rationale=f"Pairs z={z_score:.2f} vs {a} (hedge={hedge_ratio:.3f})",
                    metadata={"pair": a, "hedge_ratio": hedge_ratio, "z_score": z_score},
                ))

        if signals:
            msg = SignalsReadyMessage(
                sender_agent_id=self.agent_id,
                signals=signals,
                regime="pairs",
            )
            await self.bus.publish(topics.PAIRS_SIGNAL, msg)

    @staticmethod
    def _ou_zscore(spread: pd.Series, lookback: int = 60) -> float:
        """Ornstein-Uhlenbeck z-score: (current - mean) / std over lookback."""
        recent = spread.tail(lookback)
        mu = recent.mean()
        sigma = recent.std()
        if sigma == 0:
            return 0.0
        return float((spread.iloc[-1] - mu) / sigma)
