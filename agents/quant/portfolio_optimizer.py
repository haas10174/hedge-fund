"""Portfolio Optimizer — MVO, Black-Litterman, Risk Parity, HRP. Regime-conditional."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from config.constants import OptimizerMode, Regime, REGIME_OPTIMIZER
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import PositionSizingCompleteMessage, TargetWeights


class PortfolioOptimizerAgent(BaseQuantAgent):
    agent_id_default = "portfolio_optimizer"

    TURNOVER_PENALTY = 0.003   # 30bps per trade (roughly matching TOB)
    BLEND_NEW = 0.7            # momentum smoothing: 70% new, 30% prev

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._returns: pd.DataFrame | None = None
        self._alpha_signals: dict[str, float] = {}
        self._current_regime: str = Regime.LOW_VOL_RANGE
        self._cio_sector_allocs: dict[str, float] = {}
        self._prev_weights: dict[str, float] = {}
        self._vol_multiplier: float = 1.0

        bus.subscribe(topics.ALPHA_GENERATED, self._on_alpha)
        bus.subscribe(topics.REGIME_DETECTED, self._on_regime)
        bus.subscribe(topics.CIO_DIRECTIVE_ISSUED, self._on_cio)
        bus.subscribe(topics.VOL_TARGET_MULTIPLIER, self._on_vol_target)

    async def _on_alpha(self, msg: dict) -> None:
        sigs = msg.get("signals", [])
        self._alpha_signals = {s["ticker"]: s["llm_adjusted_score"] for s in sigs}
        await self._optimize()

    async def _on_regime(self, msg: dict) -> None:
        new_regime = msg.get("payload", {}).get("regime", self._current_regime)
        changed = new_regime != self._current_regime
        self._current_regime = new_regime
        if changed and self._returns is not None:
            await self._optimize()

    async def _on_cio(self, msg: dict) -> None:
        self._cio_sector_allocs = msg.get("directive", {}).get("sector_allocations", {})

    async def _on_vol_target(self, msg: dict) -> None:
        self._vol_multiplier = msg.get("multiplier", 1.0)

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self.sleep_until_stop(900)  # fallback every 15 min

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    async def _optimize(self) -> None:
        if self._returns is None or not self._alpha_signals:
            return

        mode = REGIME_OPTIMIZER.get(self._current_regime, OptimizerMode.HRP)
        common = [t for t in self._alpha_signals if t in self._returns.columns]
        if len(common) < 5:
            return

        ret = self._returns[common].tail(252).dropna(axis=1, how="any")
        tickers = ret.columns.tolist()

        try:
            if mode == OptimizerMode.MVO:
                weights = await self.run_in_process(_mvo, ret.values, [self._alpha_signals.get(t, 0) for t in tickers], tickers)
            elif mode == OptimizerMode.BLACK_LITTERMAN:
                weights = await self.run_in_process(_black_litterman, ret.values, [self._alpha_signals.get(t, 0) for t in tickers], tickers)
            elif mode == OptimizerMode.RISK_PARITY:
                weights = await self.run_in_process(_risk_parity, ret.values, tickers)
            else:
                weights = await self.run_in_process(_hrp, ret.values, tickers)
        except Exception as e:
            self._logger.warning("Optimization failed (%s): %s — falling back to HRP", mode, e)
            try:
                weights = await self.run_in_process(_hrp, ret.values, tickers)
            except Exception as e2:
                self._logger.error("HRP fallback also failed: %s", e2)
                return

        # Normalise en cap individuele posities (long en short)
        total = sum(abs(w) for w in weights.values())
        if total > 0:
            weights = {t: w / total for t, w in weights.items()}
        for t in list(weights.keys()):
            if weights[t] >= 0:
                weights[t] = min(weights[t], self.cfg.max_position_pct)
            else:
                # Short positie: begrens op -max_position_pct
                weights[t] = max(weights[t], -self.cfg.max_position_pct)

        # Turnover penalty: blend met vorige weights (momentum smoothing)
        if self._prev_weights:
            blended = {}
            all_tickers = set(list(weights.keys()) + list(self._prev_weights.keys()))
            for t in all_tickers:
                new_w = weights.get(t, 0.0)
                old_w = self._prev_weights.get(t, 0.0)
                blended[t] = self.BLEND_NEW * new_w + (1 - self.BLEND_NEW) * old_w
            # Verwijder bijna-nul posities na blending
            weights = {t: w for t, w in blended.items() if abs(w) > 0.001}

        # Vol target multiplier: schaal alle weights
        if self._vol_multiplier != 1.0:
            weights = {t: w * self._vol_multiplier for t, w in weights.items()}
            self._logger.info(
                "Weights geschaald met vol multiplier %.3f", self._vol_multiplier
            )

        # Update vorige weights voor volgende cyclus
        self._prev_weights = dict(weights)

        target = TargetWeights(
            weights=weights,
            optimizer_used=mode,
        )

        msg = PositionSizingCompleteMessage(
            sender_agent_id=self.agent_id,
            target_weights=target,
            regime=self._current_regime,
        )
        await self.bus.publish(topics.POSITION_SIZING_COMPLETE, msg)
        self._logger.info("Optimized portfolio (%s): %d positions", mode, len(weights))


# ─── Pure functions (run in process pool) ─────────────────────────

def _mvo(returns_arr: np.ndarray, alpha_scores: list[float], tickers: list[str]) -> dict[str, float]:
    from pypfopt import EfficientFrontier, risk_models, expected_returns
    import pandas as pd

    ret_df = pd.DataFrame(returns_arr, columns=tickers)
    mu = expected_returns.mean_historical_return(ret_df + 1)
    # Blend historical with alpha signals
    alpha = pd.Series(alpha_scores, index=tickers) * 0.02  # scale signals to return units
    mu_blended = mu * 0.5 + alpha * 0.5
    S = risk_models.CovarianceShrinkage(ret_df + 1).ledoit_wolf()
    cap = max(0.05, 1.5 / len(tickers))
    ef = EfficientFrontier(mu_blended, S, weight_bounds=(0, cap))
    ef.max_sharpe()
    weights = dict(ef.clean_weights())
    return {k: v for k, v in weights.items() if v > 0.001}


def _black_litterman(returns_arr: np.ndarray, alpha_scores: list[float], tickers: list[str]) -> dict[str, float]:
    from pypfopt import BlackLittermanModel, risk_models
    from pypfopt.black_litterman import market_implied_prior_returns
    import pandas as pd

    ret_df = pd.DataFrame(returns_arr, columns=tickers)
    S = risk_models.CovarianceShrinkage(ret_df + 1).ledoit_wolf()

    # Equal market cap proxy weights
    market_weights = pd.Series(1.0 / len(tickers), index=tickers)

    # Risicoaversie: overrendement van de marktportefeuille gedeeld door haar
    # variantie. PyPortfolioOpt biedt hiervoor market_implied_risk_aversion(),
    # maar dat verwacht een prijsreeks die we hier niet hebben — en
    # BlackLittermanModel.estimate_risk_aversion() bestaat niet, waardoor deze
    # optimizer altijd faalde en de engine stil terugviel op gelijke gewichten.
    market_var = float(market_weights @ S @ market_weights)
    market_ret = float(ret_df.mean(axis=1).mean() * 252)
    delta = (market_ret - 0.02) / market_var if market_var > 1e-12 else 2.5
    delta = float(np.clip(delta, 1.0, 10.0))    # buiten dit bereik is BL onstabiel

    prior = market_implied_prior_returns(market_weights, delta, S)

    # Views from alpha signals (positive = expect outperform)
    viewdict = {}
    for i, t in enumerate(tickers):
        if abs(alpha_scores[i]) > 0.3:
            viewdict[t] = alpha_scores[i] * 0.05  # 5% return view

    if not viewdict:
        # No strong views — use equal weight
        n = len(tickers)
        return {t: 1.0 / n for t in tickers}

    bl = BlackLittermanModel(S, pi=prior, absolute_views=viewdict)
    ret_bl = bl.bl_returns()
    cov_bl = bl.bl_cov()

    from pypfopt import EfficientFrontier
    cap = max(0.05, 1.5 / len(tickers))
    ef = EfficientFrontier(ret_bl, cov_bl, weight_bounds=(0, cap))
    ef.max_sharpe()
    weights = dict(ef.clean_weights())
    return {k: v for k, v in weights.items() if v > 0.001}


def _risk_parity(returns_arr: np.ndarray, tickers: list[str]) -> dict[str, float]:
    import pandas as pd
    try:
        import riskfolio as rp
        ret_df = pd.DataFrame(returns_arr, columns=tickers)
        port = rp.Portfolio(returns=ret_df)
        port.assets_stats(method_mu="hist", method_cov="ledoit")
        w = port.rp_optimization(model="Classic", rm="MV", hist=True)
        return dict(zip(tickers, w["weights"].values.flatten()))
    except Exception:
        # Fallback: inverse volatility
        import pandas as pd
        ret_df = pd.DataFrame(returns_arr, columns=tickers)
        inv_vol = 1.0 / ret_df.std()
        weights = inv_vol / inv_vol.sum()
        return dict(weights)


def _hrp(returns_arr: np.ndarray, tickers: list[str]) -> dict[str, float]:
    import pandas as pd
    try:
        import riskfolio as rp
        ret_df = pd.DataFrame(returns_arr, columns=tickers)
        port = rp.HCPortfolio(returns=ret_df)
        w = port.optimization(model="HRP", codependence="pearson", rm="MV", rf=0, linkage="ward")
        return dict(zip(tickers, w["weights"].values.flatten()))
    except Exception:
        # Fallback: equal weight
        n = len(tickers)
        return {t: 1.0 / n for t in tickers}
