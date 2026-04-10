"""Risk Manager Agent — VaR (3 methods), CVaR, GARCH vol, drawdown, limits."""
from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import RiskBreachMessage, RiskSnapshot


class RiskManagerAgent(BaseQuantAgent):
    agent_id_default = "risk_manager"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._returns: pd.DataFrame | None = None
        self._weights: dict[str, float] = {}
        self._nav_history: list[float] = []
        self._peak_nav: float = 1.0
        self._current_regime: str = "low_vol_range"

        bus.subscribe(topics.REGIME_DETECTED, self._on_regime)
        bus.subscribe(topics.POSITION_SIZING_COMPLETE, self._on_weights)

    async def _on_regime(self, msg: dict) -> None:
        self._current_regime = msg.get("payload", {}).get("regime", self._current_regime)

    async def _on_weights(self, msg: dict) -> None:
        self._weights = msg.get("target_weights", {}).get("weights", {})

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._returns is not None and self._weights:
                await self._compute_and_publish()
            await self.sleep_until_stop(300)  # every 5 minutes

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    def update_nav(self, nav: float) -> None:
        self._nav_history.append(nav)
        if nav > self._peak_nav:
            self._peak_nav = nav

    async def _compute_and_publish(self) -> None:
        weights = pd.Series(self._weights)
        common = self._returns.columns.intersection(weights.index)
        if len(common) < 2:
            return

        ret = self._returns[common].tail(self.cfg.var_lookback_days)
        w = weights[common]
        w = w / w.sum()

        portfolio_returns = ret @ w.values

        var_95 = self._historical_var(portfolio_returns, 0.95)
        var_975 = self._historical_var(portfolio_returns, 0.975)
        cvar_975 = self._historical_cvar(portfolio_returns, 0.975)

        current_drawdown = self._current_drawdown()
        max_dd = self._max_drawdown()
        hhi = self._herfindahl(w)
        garch_vol = self._garch_vol(portfolio_returns)

        sharpe = self._rolling_sharpe(portfolio_returns)

        snapshot = RiskSnapshot(
            portfolio_var_95=float(var_95),
            portfolio_var_975=float(var_975),
            cvar_975=float(cvar_975),
            current_drawdown=current_drawdown,
            max_drawdown=max_dd,
            concentration_hhi=float(hhi),
            sharpe_rolling=sharpe,
            regime=self._current_regime,
        )

        await self.bus.publish(topics.RISK_SNAPSHOT, {
            "topic": topics.RISK_SNAPSHOT,
            "sender_agent_id": self.agent_id,
            **snapshot.model_dump(),
        })

        await self._check_breaches(snapshot)

    async def _check_breaches(self, snap: RiskSnapshot) -> None:
        if snap.current_drawdown <= -self.cfg.drawdown_liquidate_pct:
            await self.bus.publish(topics.RISK_BREACH, RiskBreachMessage(
                sender_agent_id=self.agent_id,
                breach_type="max_drawdown_emergency",
                severity="emergency",
                details=f"Drawdown {snap.current_drawdown:.1%} exceeds liquidation threshold {self.cfg.drawdown_liquidate_pct:.1%}",
                suggested_action="Liquidate all positions immediately",
            ))
        elif snap.current_drawdown <= -self.cfg.drawdown_reduce_pct:
            await self.bus.publish(topics.RISK_BREACH, RiskBreachMessage(
                sender_agent_id=self.agent_id,
                breach_type="drawdown_warning",
                severity="critical",
                details=f"Drawdown {snap.current_drawdown:.1%}",
                suggested_action="Reduce gross exposure by 50%",
            ))
        elif snap.current_drawdown <= -self.cfg.drawdown_alert_pct:
            await self.bus.publish(topics.RISK_BREACH, RiskBreachMessage(
                sender_agent_id=self.agent_id,
                breach_type="drawdown_alert",
                severity="warning",
                details=f"Drawdown {snap.current_drawdown:.1%}",
                suggested_action="Monitor closely, tighten position limits",
            ))

        if snap.concentration_hhi > 0.15:
            await self.bus.publish(topics.RISK_BREACH, RiskBreachMessage(
                sender_agent_id=self.agent_id,
                breach_type="concentration",
                severity="warning",
                details=f"HHI concentration {snap.concentration_hhi:.3f} > 0.15",
                suggested_action="Diversify — reduce largest positions",
            ))

    # ─── Risk Metrics ─────────────────────────────────────────────

    @staticmethod
    def _historical_var(returns: pd.Series, confidence: float) -> float:
        return float(np.percentile(returns, (1 - confidence) * 100))

    @staticmethod
    def _historical_cvar(returns: pd.Series, confidence: float) -> float:
        var = np.percentile(returns, (1 - confidence) * 100)
        tail = returns[returns <= var]
        return float(tail.mean()) if len(tail) > 0 else float(var)

    def _current_drawdown(self) -> float:
        if not self._nav_history or self._peak_nav == 0:
            return 0.0
        return (self._nav_history[-1] - self._peak_nav) / self._peak_nav

    def _max_drawdown(self) -> float:
        if len(self._nav_history) < 2:
            return 0.0
        nav = pd.Series(self._nav_history)
        roll_max = nav.cummax()
        dd = (nav - roll_max) / roll_max
        return float(dd.min())

    @staticmethod
    def _herfindahl(weights: pd.Series) -> float:
        return float((weights ** 2).sum())

    @staticmethod
    def _rolling_sharpe(returns: pd.Series, periods: int = 252) -> float | None:
        if len(returns) < 30:
            return None
        r = returns.tail(periods)
        if r.std() == 0:
            return None
        return float(r.mean() / r.std() * np.sqrt(252))

    @staticmethod
    def _garch_vol(returns: pd.Series) -> float:
        """GARCH(1,1) 1-day forward volatility estimate."""
        try:
            from arch import arch_model
            am = arch_model(returns * 100, vol="Garch", p=1, q=1, dist="t")
            res = am.fit(disp="off", show_warning=False)
            forecast = res.forecast(horizon=1)
            vol = float(np.sqrt(forecast.variance.values[-1, 0])) / 100
            return vol
        except Exception:
            return float(returns.std())
