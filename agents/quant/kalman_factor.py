"""
Kalman Factor Agent — dynamische beta + PCA verborgen factoren.

Modellen:
1. Kalman Filter — tijdsvariabele beta per aandeel tov SPY
   Formule: β_t = β_{t-1} + w_t  (state transition)
            r_t = β_t * r_SPY_t + ε_t  (observation)
   Voordeel: beta past zich automatisch aan als regime verandert.
   Klassiek probleem: statische OLS beta is blind voor regime shifts.

2. PCA factor decomposition — verborgen risicofactoren
   Fama-French heeft 5 factoren. PCA vindt er 10-15 in de data.
   Component 1 ≈ markt, C2 ≈ value/growth, C3 ≈ sector rotation etc.
   Residuele alpha (na alle PCA factoren) = puurste alpha signaal.

3. Beta-adjusted momentum — momentum gecorrigeerd voor marktblootstelling
   Residual return = r_i - β_kalman * r_SPY
   Dit is de "idiosyncratische" return → hogere win rate dan ruwe momentum.

Publiceert: KALMAN_SIGNALS topic → alpha generator
Win rate impact: HOOG — verwijdert marktbewegingen uit alpha signalen.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus

logger = logging.getLogger("agent.kalman_factor")
warnings.filterwarnings("ignore")


class KalmanFactorAgent(BaseQuantAgent):
    agent_id_default = "kalman_factor"

    # Kalman hyperparameters
    TRANSITION_COV   = 1e-4   # hoe snel mag beta veranderen (Q)
    OBSERVATION_COV  = 1e-2   # observatieruis (R)
    N_PCA_COMPONENTS = 8      # aantal PCA factoren om te extraheren
    MIN_HISTORY      = 63     # minimaal 3 maanden data nodig

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._prices: pd.DataFrame | None = None

        # Kalman state per ticker
        self._beta_mean: dict[str, float] = {}    # huidige beta estimate
        self._beta_cov:  dict[str, float] = {}    # onzekerheid op beta

        bus.subscribe(topics.DATA_UPDATED, self._on_data)

    async def _on_data(self, msg: dict) -> None:
        await self.sleep_until_stop(0)  # yield to event loop
        await self._compute()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._prices is not None and len(self._prices) >= self.MIN_HISTORY:
                await self._compute()
            await self.sleep_until_stop(3600)  # elk uur

    async def _compute(self) -> None:
        if self._prices is None or len(self._prices) < self.MIN_HISTORY:
            return

        try:
            results = await self.run_in_process(self._heavy_compute, self._prices)
            await self.bus.publish(topics.KALMAN_SIGNALS, {
                "sender_agent_id": self.agent_id,
                "kalman_betas":       results["betas"],
                "residual_momentum":  results["residual_momentum"],
                "pca_loadings":       results["pca_loadings"],
                "idiosyncratic_vol":  results["idiosyncratic_vol"],
            })
            self._logger.info(
                "Kalman betas berekend voor %d tickers | PCA %d componenten",
                len(results["betas"]), self.N_PCA_COMPONENTS,
            )
        except Exception as e:
            self._logger.warning("Kalman compute fout: %s", e)

    def update_prices(self, prices: pd.DataFrame) -> None:
        self._prices = prices

    @classmethod
    def _heavy_compute(cls, prices: pd.DataFrame) -> dict[str, Any]:
        """Draait in ProcessPoolExecutor — geen async."""
        returns = prices.pct_change().dropna()

        # SPY als marktfactor (eerste kolom of "SPY")
        if "SPY" in returns.columns:
            market_ret = returns["SPY"]
            stock_ret  = returns.drop(columns=["SPY"])
        else:
            # gebruik eerste principal component als marktproxy
            market_ret = returns.iloc[:, 0]
            stock_ret  = returns.iloc[:, 1:]

        betas             = {}
        residual_momentum = {}
        idiosyncratic_vol = {}

        for ticker in stock_ret.columns:
            r = stock_ret[ticker].dropna()
            m = market_ret.reindex(r.index).dropna()
            common = r.index.intersection(m.index)
            if len(common) < 30:
                continue
            r, m = r[common], m[common]

            # ── Kalman Filter voor tijdsvariabele beta ─────────
            beta_k, cov_k = cls._kalman_beta(r.values, m.values)
            betas[ticker] = float(beta_k)

            # Residuele return (idiosyncratisch)
            residual = r - beta_k * m
            residual_momentum[ticker] = float(residual.tail(20).mean() * 252)
            idiosyncratic_vol[ticker] = float(residual.std() * np.sqrt(252))

        # ── PCA factor decomposition ───────────────────────────
        aligned = stock_ret.dropna(axis=1, thresh=int(len(stock_ret) * 0.8))
        aligned = aligned.fillna(0)
        pca_loadings = {}
        if len(aligned.columns) >= cls.N_PCA_COMPONENTS:
            try:
                centered = aligned - aligned.mean()
                cov_mat  = centered.cov().values
                vals, vecs = np.linalg.eigh(cov_mat)
                # grootste eigenwaarden eerst
                idx = np.argsort(vals)[::-1]
                top_vecs = vecs[:, idx[:cls.N_PCA_COMPONENTS]]

                # Factor scores per aandeel (hoe sterk laadt het op elke component)
                factor_returns = centered.values @ top_vecs  # T x K
                explained = vals[idx[:cls.N_PCA_COMPONENTS]] / vals.sum()

                for i, ticker in enumerate(aligned.columns):
                    loadings = top_vecs[i, :].tolist()
                    pca_loadings[ticker] = {
                        f"pc{j+1}": float(loadings[j])
                        for j in range(cls.N_PCA_COMPONENTS)
                    }
            except Exception:
                pass

        return {
            "betas":             betas,
            "residual_momentum": residual_momentum,
            "pca_loadings":      pca_loadings,
            "idiosyncratic_vol": idiosyncratic_vol,
        }

    @staticmethod
    def _kalman_beta(r: np.ndarray, m: np.ndarray,
                     Q: float = 1e-4, R: float = 1e-2) -> tuple[float, float]:
        """
        1D Kalman Filter voor tijdsvariabele beta.
        State: β_t  |  Observation: r_t = β_t * m_t + ε_t

        Predict: β_t|t-1 = β_{t-1}   P_t|t-1 = P_{t-1} + Q
        Update:  K_t = P_t|t-1 * m_t / (m_t² * P_t|t-1 + R)
                 β_t = β_t|t-1 + K_t * (r_t - β_t|t-1 * m_t)
                 P_t = (1 - K_t * m_t) * P_t|t-1
        """
        # Initialiseer met OLS beta
        if len(m) < 5:
            return 1.0, 1.0
        beta = float(np.cov(r, m)[0, 1] / (np.var(m) + 1e-10))
        P = 1.0  # initiele covariantie

        for i in range(len(r)):
            # Predict
            P_pred = P + Q
            # Update
            m_t = m[i]
            S = m_t * m_t * P_pred + R
            if S == 0:
                continue
            K = P_pred * m_t / S
            beta = beta + K * (r[i] - beta * m_t)
            P = (1 - K * m_t) * P_pred

        return beta, P
