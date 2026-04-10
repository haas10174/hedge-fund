"""Technical Analysis Agent — RSI, MACD, Bollinger, Breakout, MA crossovers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SignalPayload, SignalsReadyMessage


class TechnicalAnalysisAgent(BaseQuantAgent):
    agent_id_default = "technical_analysis"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._prices: pd.DataFrame | None = None
        self._volumes: pd.DataFrame | None = None
        self._current_regime: str = "unknown"
        bus.subscribe(topics.REGIME_DETECTED, self._on_regime)
        bus.subscribe(topics.DATA_UPDATED, self._on_data)

    async def _on_regime(self, msg: dict) -> None:
        self._current_regime = msg.get("payload", {}).get("regime", self._current_regime)

    async def _on_data(self, msg: dict) -> None:
        if self._prices is not None and len(self._prices) >= 50:
            await self._compute_and_publish()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._prices is not None and len(self._prices) >= 50:
                await self._compute_and_publish()
            await self.sleep_until_stop(900)  # every 15 min

    def update_prices(self, prices: pd.DataFrame, volumes: pd.DataFrame | None = None) -> None:
        self._prices = prices
        self._volumes = volumes

    async def _compute_and_publish(self) -> None:
        scores = self._compute_composite()
        signals = [
            SignalPayload(
                ticker=ticker,
                signal_type="technical",
                value=float(score),
                confidence=0.6,
            )
            for ticker, score in scores.items()
        ]
        msg = SignalsReadyMessage(
            sender_agent_id=self.agent_id,
            signals=signals,
            regime=self._current_regime,
        )
        await self.bus.publish(topics.SIGNALS_READY, msg)

    def _compute_composite(self) -> pd.Series:
        prices = self._prices
        composite = pd.Series(0.0, index=prices.columns)

        composite += self._rsi_signal(prices) * 0.20
        composite += self._macd_signal(prices) * 0.20
        composite += self._bollinger_signal(prices) * 0.15
        composite += self._ma_crossover_signal(prices) * 0.20
        composite += self._breakout_signal(prices) * 0.15
        composite += self._volume_signal(prices) * 0.10

        return self.cross_sectional_zscore(composite)

    @staticmethod
    def _rsi_signal(prices: pd.DataFrame, period: int = 14) -> pd.Series:
        delta = prices.diff()
        up = delta.clip(lower=0).rolling(period).mean()
        down = (-delta.clip(upper=0)).rolling(period).mean()
        rs = up / (down + 1e-10)
        rsi = 100 - 100 / (1 + rs)
        latest_rsi = rsi.iloc[-1]
        # Oversold (< 30) = positive signal, overbought (> 70) = negative
        return (50 - latest_rsi) / 50  # normalized -1 to +1

    @staticmethod
    def _macd_signal(prices: pd.DataFrame) -> pd.Series:
        ema12 = prices.ewm(span=12).mean()
        ema26 = prices.ewm(span=26).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9).mean()
        histogram = macd - signal
        return np.sign(histogram.iloc[-1])

    @staticmethod
    def _bollinger_signal(prices: pd.DataFrame, window: int = 20) -> pd.Series:
        sma = prices.rolling(window).mean()
        std = prices.rolling(window).std()
        upper = sma + 2 * std
        lower = sma - 2 * std
        last_price = prices.iloc[-1]
        band_width = upper.iloc[-1] - lower.iloc[-1]
        # Position within band: -1 = at upper (sell), +1 = at lower (buy)
        position = (sma.iloc[-1] - last_price) / (band_width / 2 + 1e-10)
        return position.clip(-1, 1)

    @staticmethod
    def _ma_crossover_signal(prices: pd.DataFrame) -> pd.Series:
        ma50 = prices.rolling(50).mean().iloc[-1]
        ma200 = prices.rolling(200).mean().iloc[-1] if len(prices) >= 200 else ma50
        # Golden cross = +1, Death cross = -1
        return np.sign(ma50 - ma200)

    @staticmethod
    def _breakout_signal(prices: pd.DataFrame, lookback: int = 52) -> pd.Series:
        high_52w = prices.rolling(lookback * 5).max().iloc[-1]  # trading days
        low_52w = prices.rolling(lookback * 5).min().iloc[-1]
        last = prices.iloc[-1]
        range_52 = high_52w - low_52w + 1e-10
        # Position in 52w range: 1 = near high (momentum), -1 = near low
        return ((last - low_52w) / range_52 - 0.5) * 2

    def _volume_signal(self, prices: pd.DataFrame, period: int = 20) -> pd.Series:
        if self._volumes is None:
            return pd.Series(0.0, index=prices.columns)
        avg_vol = self._volumes.rolling(period).mean().iloc[-1]
        latest_vol = self._volumes.iloc[-1]
        price_change = prices.pct_change().iloc[-1]
        # Volume-confirmed move: high volume + positive return = bullish
        vol_ratio = (latest_vol / (avg_vol + 1e-10)).clip(0, 3)
        return np.sign(price_change) * (vol_ratio - 1)
