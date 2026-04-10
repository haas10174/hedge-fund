"""
Daily Performance Review Agent — dagelijks rapport + feedback aan team.

Na markt-sluit analyseert deze agent:
  1. Welke trades winstgevend waren en welke niet
  2. Welke signaaltypen (technical, factor, kalman, etc.) het best presteerden
  3. Rolling Sharpe, drawdown, win rate
  4. Aanbevelingen: gewichten aanpassen per signaaltype

Deelt bevindingen via DAILY_REVIEW_READY op de bus.
Alle agents die hierop luisteren kunnen hun gedrag aanpassen.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus

logger = logging.getLogger("agent.daily_review")

# Topic voor review resultaten
DAILY_REVIEW_READY = "DAILY_REVIEW_READY"


class DailyReviewAgent(BaseQuantAgent):
    agent_id_default = "daily_review"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._returns: pd.DataFrame | None = None
        self._trade_log: list[dict] = []
        self._signal_log: list[dict] = []
        self._daily_nav: list[dict] = []
        self._signal_weights_override: dict[str, float] = {}

        bus.subscribe(topics.ORDER_FILLED, self._on_fill)
        bus.subscribe(topics.SIGNALS_READY, self._on_signal)
        bus.subscribe(topics.ALPHA_GENERATED, self._on_alpha)
        bus.subscribe(topics.DATA_UPDATED, self._on_data)

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    async def _on_fill(self, msg: dict) -> None:
        self._trade_log.append({
            "date": date.today().isoformat(),
            "ticker": msg.get("ticker", ""),
            "side": msg.get("side", ""),
            "qty": msg.get("quantity", 0),
            "price": msg.get("fill_price", 0),
        })

    async def _on_signal(self, msg: dict) -> None:
        for sig in msg.get("signals", []):
            self._signal_log.append({
                "date": date.today().isoformat(),
                "ticker": sig.get("ticker", ""),
                "signal_type": sig.get("signal_type", ""),
                "value": sig.get("value", 0),
            })

    async def _on_alpha(self, msg: dict) -> None:
        for sig in msg.get("signals", []):
            ticker = sig.get("ticker", "") if isinstance(sig, dict) else getattr(sig, "ticker", "")
            components = sig.get("component_scores", {}) if isinstance(sig, dict) else getattr(sig, "component_scores", {})
            self._signal_log.append({
                "date": date.today().isoformat(),
                "ticker": ticker,
                "signal_type": "alpha_composite",
                "value": sig.get("raw_score", 0) if isinstance(sig, dict) else getattr(sig, "raw_score", 0),
                "components": components,
            })

    async def _on_data(self, msg: dict) -> None:
        if self._returns is not None and len(self._returns) > 0:
            # Track dagelijkse portfolio return (gelijke gewichten als proxy)
            daily_ret = float(self._returns.iloc[-1].mean()) if len(self._returns) > 0 else 0.0
            self._daily_nav.append({
                "date": date.today().isoformat(),
                "daily_return": daily_ret,
            })

    async def run(self) -> None:
        while not self._stop_event.is_set():
            # Draai review elk uur
            if self._returns is not None and len(self._daily_nav) > 5:
                await self._run_daily_review()
            await self.sleep_until_stop(3600)

    async def _run_daily_review(self) -> None:
        report = self._compile_report()
        if not report:
            return

        # Publiceer naar alle agents
        await self.bus.publish(DAILY_REVIEW_READY, {
            "sender_agent_id": self.agent_id,
            "date": date.today().isoformat(),
            "report": report,
            "weight_adjustments": report.get("weight_adjustments", {}),
        })

        # Log samenvatting
        self._logger.info(
            "DAILY REVIEW | sharpe=%.2f | win_rate=%.0f%% | pnl=$%.0f | trades=%d | best=%s | worst=%s",
            report.get("rolling_sharpe", 0),
            report.get("win_rate", 0) * 100,
            report.get("total_pnl", 0),
            report.get("trade_count", 0),
            report.get("best_signal", "n/a"),
            report.get("worst_signal", "n/a"),
        )

        # Log gewichtsaanpassingen
        for signal_type, adj in report.get("weight_adjustments", {}).items():
            direction = "UP" if adj > 0 else "DOWN"
            self._logger.info(
                "  ADJUST %s: %s %.0f%% (hit_rate=%.0f%%)",
                signal_type, direction, abs(adj) * 100,
                report.get("signal_performance", {}).get(signal_type, {}).get("hit_rate", 0) * 100,
            )

    def _compile_report(self) -> dict[str, Any]:
        """Compileer dagelijks performance rapport."""
        if self._returns is None:
            return {}

        report: dict[str, Any] = {}

        # --- Rolling metrics ---
        if self._daily_nav:
            navs = pd.Series([n["daily_return"] for n in self._daily_nav[-60:]])
            if len(navs) > 5:
                mean_ret = navs.mean()
                std_ret = navs.std()
                report["rolling_sharpe"] = float(mean_ret / (std_ret + 1e-10) * np.sqrt(252))
                report["rolling_vol"] = float(std_ret * np.sqrt(252))
                cumulative = (1 + navs).cumprod()
                peak = cumulative.cummax()
                dd = (cumulative - peak) / peak
                report["max_drawdown"] = float(dd.min())
                report["cumulative_return"] = float(cumulative.iloc[-1] - 1)
            else:
                report["rolling_sharpe"] = 0.0

        # --- Trade analyse ---
        cutoff = (date.today() - timedelta(days=7)).isoformat()
        recent_trades = [t for t in self._trade_log if t["date"] >= cutoff]
        report["trade_count"] = len(recent_trades)

        # Win rate (simpel: kijk of prijs gestegen is na buy)
        wins = 0
        total_eval = 0
        total_pnl = 0.0
        for trade in recent_trades:
            ticker = trade["ticker"]
            if trade["side"] == "buy" and ticker in (self._returns.columns if self._returns is not None else []):
                # 1-dag forward return als proxy
                try:
                    last_ret = float(self._returns[ticker].iloc[-1])
                    if last_ret > 0:
                        wins += 1
                    total_pnl += last_ret * float(trade.get("qty", 0)) * float(trade.get("price", 0))
                    total_eval += 1
                except Exception:
                    pass

        report["win_rate"] = wins / max(total_eval, 1)
        report["total_pnl"] = total_pnl

        # --- Signaal performance analyse ---
        signal_perf = self._analyze_signal_performance()
        report["signal_performance"] = signal_perf

        # Beste en slechtste signaaltype
        if signal_perf:
            sorted_signals = sorted(signal_perf.items(), key=lambda x: x[1].get("hit_rate", 0), reverse=True)
            report["best_signal"] = sorted_signals[0][0] if sorted_signals else "n/a"
            report["worst_signal"] = sorted_signals[-1][0] if sorted_signals else "n/a"
        else:
            report["best_signal"] = "n/a"
            report["worst_signal"] = "n/a"

        # --- Gewichtsaanpassingen berekenen ---
        report["weight_adjustments"] = self._compute_weight_adjustments(signal_perf)

        return report

    def _analyze_signal_performance(self) -> dict[str, dict]:
        """Bereken hit rate per signaaltype over afgelopen 7 dagen."""
        if self._returns is None or not self._signal_log:
            return {}

        cutoff = (date.today() - timedelta(days=7)).isoformat()
        recent = [s for s in self._signal_log if s["date"] >= cutoff]

        if not recent:
            return {}

        df = pd.DataFrame(recent)
        if "signal_type" not in df.columns:
            return {}

        results: dict[str, dict] = {}
        for sig_type, group in df.groupby("signal_type"):
            correct = 0
            total = 0
            for _, row in group.iterrows():
                ticker = row.get("ticker", "")
                value = row.get("value", 0)
                if ticker not in self._returns.columns:
                    continue
                try:
                    fwd = float(self._returns[ticker].iloc[-1])
                    if np.sign(value) == np.sign(fwd) and abs(value) > 0.01:
                        correct += 1
                    total += 1
                except Exception:
                    pass
            if total > 0:
                results[str(sig_type)] = {
                    "hit_rate": correct / total,
                    "total_signals": total,
                    "avg_strength": float(group["value"].abs().mean()),
                }

        return results

    def _compute_weight_adjustments(self, signal_perf: dict[str, dict]) -> dict[str, float]:
        """
        Bereken aanbevolen gewichtsaanpassingen per signaaltype.
        Hit rate > 60% -> verhoog gewicht
        Hit rate < 40% -> verlaag gewicht
        """
        adjustments: dict[str, float] = {}

        for sig_type, perf in signal_perf.items():
            hr = perf.get("hit_rate", 0.5)
            total = perf.get("total_signals", 0)

            if total < 5:
                continue  # te weinig data voor conclusie

            if hr > 0.65:
                adjustments[sig_type] = +0.05  # verhoog 5%
            elif hr > 0.55:
                adjustments[sig_type] = +0.02  # licht verhogen
            elif hr < 0.35:
                adjustments[sig_type] = -0.05  # verlaag 5%
            elif hr < 0.45:
                adjustments[sig_type] = -0.02  # licht verlagen

        return adjustments

    def get_weight_overrides(self) -> dict[str, float]:
        """Geeft huidige gewichtsaanpassingen terug voor alpha generator."""
        return self._signal_weights_override
