"""Factor Model Agent — FF5 + Momentum + Quality + Low-Vol factor scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus


class FactorModelAgent(BaseQuantAgent):
    agent_id_default = "factor_model"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._prices: pd.DataFrame | None = None
        self._fundamentals: dict[str, dict] = {}
        bus.subscribe(topics.DATA_UPDATED, self._on_data)

    async def _on_data(self, msg: dict) -> None:
        if self._prices is not None and len(self._prices) >= 252:
            await self._compute_and_publish()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._prices is not None and len(self._prices) >= 252:
                await self._compute_and_publish()
            await self.sleep_until_stop(3600)

    def update_prices(self, prices: pd.DataFrame) -> None:
        self._prices = prices

    def update_fundamentals(self, fundamentals: dict[str, dict]) -> None:
        self._fundamentals = fundamentals

    async def _compute_and_publish(self) -> None:
        scores = self._compute_all_factors()
        msg = {
            "topic": topics.FACTOR_SCORES_UPDATED,
            "sender_agent_id": self.agent_id,
            "exposures": scores.to_dict(),
        }
        await self.bus.publish(topics.FACTOR_SCORES_UPDATED, msg)
        self._logger.info("Factor scores computed for %d tickers", len(scores.columns))

    def _compute_all_factors(self) -> pd.DataFrame:
        prices = self._prices
        returns = self.compute_returns(prices)
        tickers = prices.columns.tolist()

        scores: dict[str, pd.Series] = {}

        # ─── Momentum ─────────────────────────────────────────────
        # 12-1 month return (skip last month)
        scores["momentum"] = self._momentum(prices)

        # ─── Low Volatility ───────────────────────────────────────
        scores["low_vol"] = self._low_volatility(returns)

        # ─── Value (HML proxy) ────────────────────────────────────
        scores["value"] = self._value_score()

        # ─── Size (SMB proxy) ─────────────────────────────────────
        scores["size"] = self._size_score()

        # ─── Profitability (RMW proxy) ────────────────────────────
        scores["profitability"] = self._profitability_score()

        # ─── Investment (CMA proxy) ───────────────────────────────
        scores["investment"] = self._investment_score()

        # ─── Quality (composite) ──────────────────────────────────
        scores["quality"] = self._quality_composite()

        # Cross-sectional z-score each factor
        result_df = pd.DataFrame(scores).reindex(columns=list(scores.keys())).astype(float)
        for col in result_df.columns:
            result_df[col] = self.cross_sectional_zscore(result_df[col])
            result_df[col] = self.winsorize(result_df[col])

        return result_df.T  # factors x tickers

    def _momentum(self, prices: pd.DataFrame) -> pd.Series:
        if len(prices) < 252:
            return pd.Series(0.0, index=prices.columns)
        ret_12_1 = prices.iloc[-252] / prices.iloc[-21] - 1  # 12-1 month
        return ret_12_1

    def _low_volatility(self, returns: pd.DataFrame) -> pd.Series:
        vol_60 = returns.tail(60).std() * np.sqrt(252)
        return -vol_60  # lower vol = higher score

    def _value_score(self) -> pd.Series:
        scores = {}
        for ticker, fd in self._fundamentals.items():
            ep = 1.0 / fd.get("pe_ratio", 20) if fd.get("pe_ratio", 0) > 0 else 0
            bp = 1.0 / fd.get("pb_ratio", 3) if fd.get("pb_ratio", 0) > 0 else 0
            scores[ticker] = (ep + bp) / 2
        return pd.Series(scores)

    def _size_score(self) -> pd.Series:
        scores = {}
        for ticker, fd in self._fundamentals.items():
            mktcap = fd.get("market_cap", 1e10)
            scores[ticker] = -np.log(mktcap + 1)  # small cap = higher score
        return pd.Series(scores)

    def _profitability_score(self) -> pd.Series:
        scores = {}
        for ticker, fd in self._fundamentals.items():
            scores[ticker] = fd.get("roe", 0) * 0.4 + fd.get("roa", 0) * 0.3 + fd.get("gross_margin", 0) * 0.3
        return pd.Series(scores)

    def _investment_score(self) -> pd.Series:
        scores = {}
        for ticker, fd in self._fundamentals.items():
            asset_growth = fd.get("asset_growth", 0)
            scores[ticker] = -asset_growth  # low investment = CMA high (conservative)
        return pd.Series(scores)

    def _quality_composite(self) -> pd.Series:
        scores = {}
        for ticker, fd in self._fundamentals.items():
            roe_stability = fd.get("roe_stability", 0)
            earnings_accruals = -fd.get("accruals", 0)  # low accruals = high quality
            low_leverage = -fd.get("debt_to_equity", 0)
            scores[ticker] = (roe_stability + earnings_accruals + low_leverage) / 3
        return pd.Series(scores)
