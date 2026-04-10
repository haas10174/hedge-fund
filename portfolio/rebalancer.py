"""
TOB-aware smart rebalancer.

Probleem uit backtest: 549 rebalances over 6 jaar = $17,782 TOB (3.45% drag p.j.)
Oplossing: rebalanceer alleen als het LOONT na aftrek van TOB.

Strategie:
1. Bereken verwachte alpha van rebalance (gewichtswijziging × alpha score)
2. Bereken TOB kosten van die trades
3. Rebalanceer alleen als expected_alpha_gain > tob_cost × drempel_factor
4. Maximaal 2x per week (maandag + donderdag) tenzij risk breach
5. Regime change → altijd rebalanceren
6. Drawdown breach → altijd rebalanceren (risk management eerst)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, date
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RebalanceDecision:
    should_rebalance: bool
    trigger: str                        # "threshold" | "regime_change" | "scheduled" | "risk_breach" | "tob_not_worth_it"
    orders: list[dict[str, Any]]        # [{ticker, side, weight_delta, estimated_tob}]
    total_turnover: float
    estimated_tob: float
    expected_alpha_gain: float
    net_expected_value: float
    reasoning: str


class TOBAwareRebalancer:
    """
    Bepaalt OF en WANNEER te rebalanceren, rekening houdend met Belgische TOB.
    """

    # Configuratie
    MAX_REBALANCES_PER_WEEK = 2
    TOB_RATE = 0.0035           # 0.35% per transactie
    MIN_ALPHA_TO_TOB_RATIO = 2.0  # verwachte alpha moet 2x de TOB kosten zijn
    MIN_WEIGHT_DELTA = 0.02     # 2% minimum wijziging
    SCHEDULED_DAYS = {0, 3}     # maandag=0, donderdag=3

    def __init__(
        self,
        nav: float = 100_000.0,
        tob_rate: float = 0.0035,
        min_alpha_to_tob_ratio: float = 2.0,
    ) -> None:
        self.nav = nav
        self.tob_rate = tob_rate
        self.min_alpha_to_tob_ratio = min_alpha_to_tob_ratio
        self._rebalances_this_week: int = 0
        self._week_start: date | None = None

    def should_rebalance(
        self,
        current_weights: dict[str, float],
        target_weights: dict[str, float],
        alpha_scores: dict[str, float],
        regime_changed: bool = False,
        risk_breach: bool = False,
    ) -> RebalanceDecision:

        # Reset wekelijkse teller
        today = date.today()
        week = today.isocalendar()[1]
        if self._week_start != today:
            if today.weekday() == 0:  # maandag
                self._rebalances_this_week = 0
            self._week_start = today

        # ── Risk breach: altijd rebalanceren ─────────────────────
        if risk_breach:
            orders = self._compute_orders(current_weights, target_weights)
            tob = self._estimate_tob(orders)
            return RebalanceDecision(
                should_rebalance=True,
                trigger="risk_breach",
                orders=orders,
                total_turnover=sum(abs(o["weight_delta"]) for o in orders),
                estimated_tob=tob,
                expected_alpha_gain=9999,
                net_expected_value=9999,
                reasoning="Risk breach — onmiddellijk rebalanceren ongeacht kosten",
            )

        # ── Regime change: rebalanceren ───────────────────────────
        if regime_changed:
            orders = self._compute_orders(current_weights, target_weights)
            tob = self._estimate_tob(orders)
            return RebalanceDecision(
                should_rebalance=True,
                trigger="regime_change",
                orders=orders,
                total_turnover=sum(abs(o["weight_delta"]) for o in orders),
                estimated_tob=tob,
                expected_alpha_gain=9999,
                net_expected_value=9999,
                reasoning="Regime verandering — portfolio aanpassen aan nieuw regime",
            )

        # ── Limiet: max rebalances per week ───────────────────────
        if self._rebalances_this_week >= self.MAX_REBALANCES_PER_WEEK:
            return RebalanceDecision(
                should_rebalance=False,
                trigger="tob_not_worth_it",
                orders=[], total_turnover=0, estimated_tob=0,
                expected_alpha_gain=0, net_expected_value=0,
                reasoning=f"Max {self.MAX_REBALANCES_PER_WEEK}x/week limiet bereikt (TOB bescherming)",
            )

        # ── Alleen op geplande dagen (ma + do) ───────────────────
        if today.weekday() not in self.SCHEDULED_DAYS:
            return RebalanceDecision(
                should_rebalance=False,
                trigger="scheduled",
                orders=[], total_turnover=0, estimated_tob=0,
                expected_alpha_gain=0, net_expected_value=0,
                reasoning=f"Geen rebalance dag (alleen ma/do) — huidige dag: {today.strftime('%A')}",
            )

        # ── Bereken orders en TOB kosten ─────────────────────────
        orders = self._compute_orders(current_weights, target_weights)
        if not orders:
            return RebalanceDecision(
                should_rebalance=False,
                trigger="threshold",
                orders=[], total_turnover=0, estimated_tob=0,
                expected_alpha_gain=0, net_expected_value=0,
                reasoning="Geen significante gewichtswijzigingen (< drempel)",
            )

        tob = self._estimate_tob(orders)
        alpha_gain = self._estimate_alpha_gain(orders, alpha_scores)
        net_ev = alpha_gain - tob

        # ── TOB-alpha check ───────────────────────────────────────
        if tob > 0 and alpha_gain / tob < self.min_alpha_to_tob_ratio:
            return RebalanceDecision(
                should_rebalance=False,
                trigger="tob_not_worth_it",
                orders=orders,
                total_turnover=sum(abs(o["weight_delta"]) for o in orders),
                estimated_tob=tob,
                expected_alpha_gain=alpha_gain,
                net_expected_value=net_ev,
                reasoning=(
                    f"TOB kosten (${tob:.0f}) niet gerechtvaardigd "
                    f"door verwachte alpha (${alpha_gain:.0f}) — "
                    f"ratio={alpha_gain/max(tob,1):.1f}x < drempel={self.min_alpha_to_tob_ratio}x"
                ),
            )

        self._rebalances_this_week += 1

        return RebalanceDecision(
            should_rebalance=True,
            trigger="threshold",
            orders=orders,
            total_turnover=sum(abs(o["weight_delta"]) for o in orders),
            estimated_tob=tob,
            expected_alpha_gain=alpha_gain,
            net_expected_value=net_ev,
            reasoning=(
                f"Rebalance goedgekeurd: alpha=${alpha_gain:.0f} / TOB=${tob:.0f} "
                f"= {alpha_gain/max(tob,1):.1f}x (> {self.min_alpha_to_tob_ratio}x drempel)"
            ),
        )

    def _compute_orders(
        self,
        current: dict[str, float],
        target: dict[str, float],
    ) -> list[dict[str, Any]]:
        orders = []
        all_tickers = set(current.keys()) | set(target.keys())

        for ticker in all_tickers:
            cur_w = current.get(ticker, 0.0)
            tgt_w = target.get(ticker, 0.0)
            delta = tgt_w - cur_w

            if abs(delta) < self.MIN_WEIGHT_DELTA:
                continue
            if abs(delta * self.nav) < 200:  # < $200 niet de moeite
                continue

            orders.append({
                "ticker": ticker,
                "side": "buy" if delta > 0 else "sell",
                "weight_delta": delta,
                "estimated_usd": abs(delta) * self.nav,
                "estimated_tob": abs(delta) * self.nav * self.tob_rate,
            })

        return sorted(orders, key=lambda x: abs(x["weight_delta"]), reverse=True)

    def _estimate_tob(self, orders: list[dict]) -> float:
        return sum(o["estimated_tob"] for o in orders)

    def _estimate_alpha_gain(
        self,
        orders: list[dict],
        alpha_scores: dict[str, float],
        horizon_days: int = 20,
        annual_alpha_per_unit: float = 0.15,  # 15% p.j. per unit alpha score
    ) -> float:
        """
        Schat verwachte P&L van rebalance in dollars.
        Formule: Σ |delta_weight| × nav × alpha_score × (horizon/252) × annual_alpha
        """
        total = 0.0
        for order in orders:
            ticker = order["ticker"]
            score = abs(alpha_scores.get(ticker, 0.0))
            if order["side"] == "sell" and alpha_scores.get(ticker, 0) > 0:
                score = 0.0  # verkopen terwijl alpha positief = niet logisch
            expected_return = score * annual_alpha_per_unit * (horizon_days / 252)
            total += abs(order["estimated_usd"]) * expected_return
        return total

    def update_nav(self, nav: float) -> None:
        self.nav = nav
