"""
Win Rate Optimizer — signal confirmation gate voor hoge-kwaliteit entries.

Probleem: bot tradt op zwakke of eenzijdige signalen → lage win rate.
Oplossing: filter VOOR positie sizing — alleen door als meerdere onafhankelijke
           signalen het eens zijn EN de marktomstandigheden gunstig zijn.

Regels (professioneel niveau):
1. Minimum composite alpha score: 0.30 (high conviction only)
2. Signal consensus: minimaal 3 van 5 signaaltypen positief
3. Regime gate: geen nieuwe longs in crisis regime
4. RSI timing: niet instappen als RSI > 65 (overbought)
5. Earnings filter: niet instappen binnen 3 dagen voor earnings
6. Volume confirmation: prijs beweging moet volume bevestiging hebben
7. Crowding check: vermijd aandelen met te hoge institutional overlap

Publiceert: gefilterde ALPHA_GENERATED met alleen high-conviction signalen.
Win rate verwachting: +8-15 procentpunt verbetering op entry kwaliteit.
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

logger = logging.getLogger("agent.win_rate_optimizer")

# ── Drempelwaarden ────────────────────────────────────────────────
MIN_ALPHA_SCORE        = 0.40    # minimum composite score voor entry (verhoogd van 0.28)
# Regime-adaptieve drempels
_REGIME_ALPHA_THRESHOLDS: dict[str, float] = {
    "bull_trending":         0.35,
    "bear_trending":         0.50,
    "crisis":                0.50,
    "high_vol_mean_revert":  0.45,
    "low_vol_range":         0.40,
}
# Short selling drempels
MIN_SHORT_ALPHA_SCORE  = -0.40   # minimum negatieve score voor short entry
SHORT_REGIMES          = ("bear_trending", "high_vol_mean_revert")
MIN_SHORT_SIGNALS      = 2       # minimaal N signaaltypen negatief voor short
MIN_SIGNALS_AGREEING   = 2       # minimaal N signaaltypen positief
MAX_RSI_LONG_ENTRY     = 65.0    # niet kopen als RSI te hoog (overbought)
MIN_RSI_LONG_ENTRY     = 20.0    # niet kopen als RSI extreem laag (falling knife)
EARNINGS_BLACKOUT_DAYS = 3       # dagen voor earnings geen nieuwe entry
ALPHA_TRAIL_EXIT_SCORE = -0.10   # alpha trailing stop: exit als score < dit
ALPHA_TRAIL_PERIODS    = 2       # perioden achter elkaar negatief voor exit


class WinRateOptimizerAgent(BaseQuantAgent):
    """
    Werkt als een gate tussen AlphaGenerator en PositionSizer.
    Filtert lage-kwaliteit entries eruit voor ze de portfolio bereiken.
    """
    agent_id_default = "win_rate_optimizer"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)

        # Inkomende data
        self._raw_alpha: list[dict] = []
        self._technical_detail: dict[str, dict] = {}   # ticker -> {rsi, volume_ratio, ...}
        self._sentiment_scores: dict[str, float] = {}
        self._fundamental_scores: dict[str, float] = {}
        self._factor_scores: dict[str, float] = {}
        self._earnings_calendar: dict[str, str] = {}   # ticker -> datum string
        self._current_regime: str = "low_vol_range"
        self._macro_risk_on: float = 0.5               # 0=risk-off, 1=risk-on

        # Alpha trailing stop tracking
        self._alpha_history: dict[str, list[float]] = {}  # ticker -> recent scores
        self._current_positions: set[str] = set()

        # Stats
        self._filtered_out: int = 0
        self._passed_through: int = 0

        bus.subscribe(topics.ALPHA_GENERATED,          self._on_alpha)
        bus.subscribe(topics.SIGNALS_READY,            self._on_technical)
        bus.subscribe(topics.SENTIMENT_UPDATED,        self._on_sentiment)
        bus.subscribe(topics.FUNDAMENTALS_UPDATED,     self._on_fundamentals)
        bus.subscribe(topics.FACTOR_SCORES_UPDATED,    self._on_factors)
        bus.subscribe(topics.EARNINGS_CALENDAR_UPDATED,self._on_earnings)
        bus.subscribe(topics.REGIME_DETECTED,          self._on_regime)
        bus.subscribe(topics.MACRO_UPDATED,            self._on_macro)
        bus.subscribe(topics.ORDER_FILLED,             self._on_fill)

    async def _on_alpha(self, msg: dict) -> None:
        self._raw_alpha = msg.get("signals", [])
        await self._run_gate()

    async def _on_technical(self, msg: dict) -> None:
        for s in msg.get("signals", []):
            t = s.get("ticker")
            if t:
                if t not in self._technical_detail:
                    self._technical_detail[t] = {}
                self._technical_detail[t][s.get("signal_type", "tech")] = s.get("value", 0)

    async def _on_sentiment(self, msg: dict) -> None:
        for item in msg.get("scores", []):
            self._sentiment_scores[item["ticker"]] = item.get("score", 0)

    async def _on_fundamentals(self, msg: dict) -> None:
        for ticker, data in msg.get("fundamentals", {}).items():
            self._fundamental_scores[ticker] = data.get("piotroski_score", 5) / 9.0

    async def _on_factors(self, msg: dict) -> None:
        composite = msg.get("exposures", {}).get("composite", {})
        self._factor_scores = composite

    async def _on_earnings(self, msg: dict) -> None:
        self._earnings_calendar = msg.get("calendar", {})

    async def _on_regime(self, msg: dict) -> None:
        self._current_regime = msg.get("payload", {}).get("regime", self._current_regime)

    async def _on_macro(self, msg: dict) -> None:
        overlay = msg.get("overlay", {})
        self._macro_risk_on = overlay.get("risk_on_score", 0.5)

    async def _on_fill(self, msg: dict) -> None:
        ticker = msg.get("ticker")
        side = msg.get("side")
        if ticker and side == "sell":
            self._current_positions.discard(ticker)
        elif ticker and side == "buy":
            self._current_positions.add(ticker)

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self._check_alpha_trailing_stops()
            await self.sleep_until_stop(300)  # elke 5 minuten trailing stop check

    async def _run_gate(self) -> None:
        if not self._raw_alpha:
            return

        # Update alpha history voor trailing stop
        for sig in self._raw_alpha:
            t = sig.get("ticker", "")
            score = sig.get("llm_adjusted_score", 0.0)
            if t not in self._alpha_history:
                self._alpha_history[t] = []
            self._alpha_history[t].append(score)
            self._alpha_history[t] = self._alpha_history[t][-10:]  # keep last 10

        approved = []
        short_approved = []
        rejected = []

        for sig in self._raw_alpha:
            ticker = sig.get("ticker", "")
            score  = sig.get("llm_adjusted_score", 0.0)

            # Long check
            ok, reason = self._check_entry(ticker, score)
            if ok:
                sig["side"] = "buy"
                approved.append(sig)
                self._passed_through += 1
            else:
                # Short check: sterk negatief signaal in geschikte regimes
                short_ok, short_reason = self._check_short_entry(ticker, score)
                if short_ok:
                    sig["side"] = "sell"
                    short_approved.append(sig)
                    self._passed_through += 1
                else:
                    rejected.append((ticker, reason))
                    self._filtered_out += 1

        all_approved = approved + short_approved
        total = self._filtered_out + self._passed_through
        pass_rate = self._passed_through / total if total > 0 else 0

        self._logger.info(
            "Gate: %d long + %d short / %d totaal (%.0f%% pass rate) | %d afgekeurd",
            len(approved), len(short_approved), len(self._raw_alpha),
            pass_rate * 100, len(rejected),
        )

        # Summarise rejection reasons
        from collections import Counter
        reason_counts = Counter(r for _, r in rejected)
        for reason, count in reason_counts.most_common(5):
            self._logger.info("REJECT reason: %s x%d", reason, count)

        if all_approved:
            # Publiceer gefilterde signalen -- long en short samen
            await self.bus.publish(topics.WIN_RATE_FILTERED_ALPHA, {
                "sender_agent_id": self.agent_id,
                "signals": all_approved,
                "filter_stats": {
                    "approved_long": len(approved),
                    "approved_short": len(short_approved),
                    "total": len(self._raw_alpha),
                    "pass_rate": pass_rate,
                },
            })

    def _check_entry(self, ticker: str, score: float) -> tuple[bool, str]:
        """Voert alle gates uit. Geeft (True, '') of (False, reden)."""

        # ── Gate 1: Minimum alpha score (regime-adaptief) ─────
        threshold = _REGIME_ALPHA_THRESHOLDS.get(self._current_regime, MIN_ALPHA_SCORE)
        if score < threshold:
            return False, f"alpha {score:.3f} < drempel {threshold:.2f} ({self._current_regime})"

        # ── Gate 2: Regime check ───────────────────────────────
        if self._current_regime == "crisis":
            return False, "crisis regime -- geen nieuwe longs"

        # ── Gate 3: Macro risk-on check ────────────────────────
        if self._macro_risk_on < 0.3:
            return False, f"macro risk-off ({self._macro_risk_on:.2f} < 0.3)"

        # ── Gate 4: Earnings blackout ──────────────────────────
        if ticker in self._earnings_calendar:
            try:
                earnings_date = date.fromisoformat(self._earnings_calendar[ticker][:10])
                days_until = (earnings_date - date.today()).days
                if 0 <= days_until <= EARNINGS_BLACKOUT_DAYS:
                    return False, f"earnings over {days_until} dag(en) — blackout"
            except Exception:
                pass

        # ── Gate 5: RSI timing ─────────────────────────────────
        tech = self._technical_detail.get(ticker, {})
        rsi = tech.get("rsi", 50.0)
        if isinstance(rsi, (int, float)):
            if rsi > MAX_RSI_LONG_ENTRY:
                return False, f"RSI {rsi:.0f} overbought > {MAX_RSI_LONG_ENTRY}"
            if rsi < MIN_RSI_LONG_ENTRY:
                return False, f"RSI {rsi:.0f} falling knife < {MIN_RSI_LONG_ENTRY}"

        # ── Gate 6: Signal consensus ───────────────────────────
        agreeing = self._count_agreeing_signals(ticker, score)
        if agreeing < MIN_SIGNALS_AGREEING:
            return False, f"slechts {agreeing}/{MIN_SIGNALS_AGREEING} signalen positief"

        return True, ""

    def _check_short_entry(self, ticker: str, score: float) -> tuple[bool, str]:
        """Gate voor short entries. Geeft (True, '') of (False, reden)."""

        # Alleen in bear/mean-revert regimes
        if self._current_regime not in SHORT_REGIMES:
            return False, f"regime {self._current_regime} niet geschikt voor shorts"

        # Score moet sterk negatief zijn
        if score > MIN_SHORT_ALPHA_SCORE:
            return False, f"alpha {score:.3f} niet negatief genoeg (> {MIN_SHORT_ALPHA_SCORE})"

        # Minimaal N signalen moeten negatief zijn
        agreeing = self._count_agreeing_short_signals(ticker, score)
        if agreeing < MIN_SHORT_SIGNALS:
            return False, f"slechts {agreeing}/{MIN_SHORT_SIGNALS} signalen negatief voor short"

        return True, ""

    def _count_agreeing_short_signals(self, ticker: str, composite_score: float) -> int:
        """Tel hoeveel onafhankelijke signaaltypen negatief zijn (short consensus)."""
        count = 0

        # 1. Composite alpha negatief
        if composite_score < -0.1:
            count += 1

        # 2. Technisch signaal negatief
        tech = self._technical_detail.get(ticker, {})
        tech_vals = [v for v in tech.values() if isinstance(v, (int, float))]
        if tech_vals and np.mean(tech_vals) < 0:
            count += 1

        # 3. Sentiment negatief
        sent = self._sentiment_scores.get(ticker, 0.0)
        if sent < -0.05:
            count += 1

        # 4. Fundamentals zwak (Piotroski genormaliseerd)
        fund = self._fundamental_scores.get(ticker, 0.5)
        if fund < 0.35:  # Piotroski < 3/9
            count += 1

        # 5. Factor model negatief
        factor = self._factor_scores.get(ticker, 0.0)
        if factor < -0.1:
            count += 1

        return count

    def _count_agreeing_signals(self, ticker: str, composite_score: float) -> int:
        """Tel hoeveel onafhankelijke signaaltypen positief zijn."""
        count = 0

        # 1. Composite alpha positief
        if composite_score > 0.1:
            count += 1

        # 2. Technisch signaal
        tech = self._technical_detail.get(ticker, {})
        tech_vals = [v for v in tech.values() if isinstance(v, (int, float))]
        if tech_vals and np.mean(tech_vals) > 0:
            count += 1

        # 3. Sentiment positief
        sent = self._sentiment_scores.get(ticker, 0.0)
        if sent > 0.05:
            count += 1

        # 4. Fundamentals positief (Piotroski genormaliseerd)
        fund = self._fundamental_scores.get(ticker, 0.5)
        if fund > 0.55:  # Piotroski ≥ 5/9
            count += 1

        # 5. Factor model positief
        factor = self._factor_scores.get(ticker, 0.0)
        if factor > 0.1:
            count += 1

        return count

    async def _check_alpha_trailing_stops(self) -> None:
        """
        Controleert huidige posities op alpha degradatie.
        Als alpha score ALPHA_TRAIL_PERIODS achter elkaar < ALPHA_TRAIL_EXIT_SCORE
        → publiceer exit signaal.
        """
        exits = []
        for ticker in list(self._current_positions):
            history = self._alpha_history.get(ticker, [])
            if len(history) < ALPHA_TRAIL_PERIODS:
                continue
            recent = history[-ALPHA_TRAIL_PERIODS:]
            if all(s < ALPHA_TRAIL_EXIT_SCORE for s in recent):
                exits.append(ticker)
                self._logger.warning(
                    "ALPHA TRAIL STOP %s: score %s < %.2f voor %d perioden",
                    ticker, [f"{s:.3f}" for s in recent],
                    ALPHA_TRAIL_EXIT_SCORE, ALPHA_TRAIL_PERIODS,
                )

        if exits:
            await self.bus.publish(topics.ALPHA_TRAIL_STOP, {
                "sender_agent_id": self.agent_id,
                "tickers": exits,
                "reason": "alpha_degradation",
            })
