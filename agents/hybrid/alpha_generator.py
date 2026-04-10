"""Alpha Generator — quant signal fusion → LLM qualitative review → final alpha."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agents.base.hybrid_agent import BaseHybridAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import AlphaGeneratedMessage, AlphaSignal

_SYSTEM = """You are a senior portfolio manager reviewing quantitative alpha signals.
Your job is to validate or adjust the top and bottom alpha candidates.
Look for: momentum crowding, value traps, sentiment/price divergence, earnings risk.
Adjust confidence levels and scores based on qualitative factors.
Be specific — explain why you adjust each ticker's score.
"""


class LLMAlphaReview(BaseModel):
    reviews: list[dict]  # [{ticker, adjusted_score, confidence, rationale}]
    overall_market_assessment: str


class AlphaGeneratorAgent(BaseHybridAgent):
    agent_id_default = "alpha_generator"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._factor_scores: dict[str, dict[str, float]] = {}   # factor -> {ticker: score}
        self._technical_scores: dict[str, float] = {}
        self._sentiment_scores: dict[str, float] = {}
        self._fundamental_scores: dict[str, float] = {}
        self._macro_overlay: dict[str, float] = {}
        self._sector_biases: dict[str, float] = {}
        self._current_regime: str = "low_vol_range"
        self._latest_news: dict[str, str] = {}  # ticker -> recent headline

        # Nieuwe win-rate signalen
        self._kalman_residual: dict[str, float] = {}      # idiosyncratisch momentum
        self._momentum_enhanced: dict[str, float] = {}    # Bayes + decay adjusted
        self._earnings_revision: dict[str, float] = {}    # analistenherzieningen
        self._short_squeeze: dict[str, float] = {}        # squeeze setup score

        bus.subscribe(topics.FACTOR_SCORES_UPDATED,       self._on_factors)
        bus.subscribe(topics.SIGNALS_READY,               self._on_technical)
        bus.subscribe(topics.SENTIMENT_UPDATED,           self._on_sentiment)
        bus.subscribe(topics.FUNDAMENTALS_UPDATED,        self._on_fundamentals)
        bus.subscribe(topics.MACRO_UPDATED,               self._on_macro)
        bus.subscribe(topics.REGIME_DETECTED,             self._on_regime)
        bus.subscribe(topics.KALMAN_SIGNALS,              self._on_kalman)
        bus.subscribe(topics.MOMENTUM_ALPHA_SIGNALS,      self._on_momentum_enhanced)
        bus.subscribe(topics.EARNINGS_REVISION_SIGNALS,   self._on_earnings_revision)
        bus.subscribe(topics.SHORT_SQUEEZE_SIGNALS,       self._on_short_squeeze)
        bus.subscribe(topics.DAILY_REVIEW_READY,             self._on_daily_review)

        # Gewichtsaanpassingen van daily review
        self._review_weight_adj: dict[str, float] = {}

    async def _on_daily_review(self, msg: dict) -> None:
        """Pas signaalgewichten aan op basis van dagelijks performance review."""
        adj = msg.get("weight_adjustments", {})
        if adj:
            self._review_weight_adj = adj
            self._logger.info("Daily review gewichten ontvangen: %s", adj)

    async def _on_factors(self, msg: dict) -> None:
        self._factor_scores = msg.get("exposures", {})
        await self._trigger_if_ready()

    async def _on_technical(self, msg: dict) -> None:
        for s in msg.get("signals", []):
            if s.get("signal_type") == "technical":
                self._technical_scores[s["ticker"]] = s["value"]
        await self._trigger_if_ready()

    async def _on_sentiment(self, msg: dict) -> None:
        for s in msg.get("signals", []):
            self._sentiment_scores[s["ticker"]] = s["combined_score"]

    async def _on_fundamentals(self, msg: dict) -> None:
        for s in msg.get("signals", []):
            self._fundamental_scores[s["ticker"]] = s["score"]

    async def _on_macro(self, msg: dict) -> None:
        self._macro_overlay = msg.get("overlay", {})
        self._sector_biases = self._macro_overlay.get("sector_biases", {})

    async def _on_kalman(self, msg: dict) -> None:
        self._kalman_residual = msg.get("residual_momentum", {})

    async def _on_momentum_enhanced(self, msg: dict) -> None:
        self._momentum_enhanced = msg.get("enhanced_scores", {})

    async def _on_earnings_revision(self, msg: dict) -> None:
        self._earnings_revision = msg.get("revision_scores", {})

    async def _on_short_squeeze(self, msg: dict) -> None:
        self._short_squeeze = msg.get("squeeze_scores", {})

    async def _on_regime(self, msg: dict) -> None:
        new_regime = msg.get("payload", {}).get("regime", self._current_regime)
        changed = new_regime != self._current_regime
        self._current_regime = new_regime
        if changed:
            await self._trigger_if_ready()

    async def _trigger_if_ready(self) -> None:
        if self._technical_scores and self._factor_scores:
            result = await self.run_pipeline()
            if result.get("signals"):
                msg = AlphaGeneratedMessage(
                    sender_agent_id=self.agent_id,
                    signals=result["signals"],
                    regime=self._current_regime,
                )
                await self.bus.publish(topics.ALPHA_GENERATED, msg)

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self.sleep_until_stop(900)

    # ─── Two-Stage Pipeline ───────────────────────────────────────

    def _get_regime_weights(self) -> dict[str, float]:
        """Regime-adaptieve gewichten voor signaal fusie."""
        regime = self._current_regime

        if regime == "bull_trending":
            return {
                "technical": 0.20, "factor": 0.15, "sentiment": 0.10,
                "fundamental": 0.10, "macro": 0.05, "kalman": 0.15,
                "momentum_enhanced": 0.10, "earnings_revision": 0.10,
                "short_squeeze": 0.05,
            }
        elif regime in ("bear_trending", "crisis"):
            # Defensief: low_vol/quality factoren domineren, momentum laag
            return {
                "technical": 0.10, "factor": 0.30, "sentiment": -0.05,
                "fundamental": 0.20, "macro": 0.10, "kalman": 0.10,
                "momentum_enhanced": 0.10, "earnings_revision": 0.05,
                "short_squeeze": 0.00,
            }
        elif regime == "high_vol_mean_revert":
            # Mean-reversion: value en low_vol omhoog, momentum omlaag
            return {
                "technical": 0.15, "factor": 0.25, "sentiment": 0.05,
                "fundamental": 0.20, "macro": 0.05, "kalman": 0.10,
                "momentum_enhanced": 0.10, "earnings_revision": 0.10,
                "short_squeeze": 0.00,
            }
        else:
            # low_vol_range (default) -- gebalanceerd
            return {
                "technical": 0.15, "factor": 0.20, "sentiment": 0.10,
                "fundamental": 0.15, "macro": 0.05, "kalman": 0.15,
                "momentum_enhanced": 0.10, "earnings_revision": 0.10,
                "short_squeeze": 0.05,
            }

    async def compute_quant_signals(self) -> dict[str, Any]:
        tickers = set(self._technical_scores.keys())
        if not tickers:
            return {"signals": [], "confidence": 0.0}

        # Regime-adaptieve gewichten + daily review adjustments
        w = self._get_regime_weights()
        if self._review_weight_adj:
            for sig_type, adj in self._review_weight_adj.items():
                if sig_type in w:
                    w[sig_type] = max(0.01, w[sig_type] + adj)
        scores: dict[str, float] = {}

        for ticker in tickers:
            score = 0.0
            weight_sum = 0.0

            # Technical
            if ticker in self._technical_scores:
                wt = w["technical"]
                score += self._technical_scores[ticker] * wt
                weight_sum += abs(wt)

            # Factor composite
            factor_composite = self._get_factor_composite(ticker)
            wt = w["factor"]
            score += factor_composite * wt
            weight_sum += abs(wt)

            # Sentiment (negatief gewicht in bear/crisis = contrarian)
            if ticker in self._sentiment_scores:
                wt = w["sentiment"]
                score += self._sentiment_scores[ticker] * wt
                weight_sum += abs(wt)

            # Fundamental
            if ticker in self._fundamental_scores:
                wt = w["fundamental"]
                score += self._fundamental_scores[ticker] * wt
                weight_sum += abs(wt)

            # Macro sector bias
            wt = w["macro"]
            macro_score = self._macro_overlay.get("risk_on_score", 0) * wt
            score += macro_score
            weight_sum += abs(wt)

            # Kalman residual momentum
            if ticker in self._kalman_residual:
                wt = w["kalman"]
                kal = float(np.clip(self._kalman_residual[ticker], -1, 1))
                score += kal * wt
                weight_sum += abs(wt)

            # Bayesian + decay momentum
            if ticker in self._momentum_enhanced:
                wt = w["momentum_enhanced"]
                score += self._momentum_enhanced[ticker] * wt
                weight_sum += abs(wt)

            # Earnings revision
            if ticker in self._earnings_revision:
                wt = w["earnings_revision"]
                score += self._earnings_revision[ticker] * wt
                weight_sum += abs(wt)

            # Short squeeze setup
            if ticker in self._short_squeeze:
                wt = w["short_squeeze"]
                score += self._short_squeeze[ticker] * wt
                weight_sum += abs(wt)

            if weight_sum > 0:
                scores[ticker] = score / weight_sum

        if not scores:
            return {"signals": [], "confidence": 0.0}

        scores_series = pd.Series(scores)
        scores_normalized = (scores_series - scores_series.mean()) / (scores_series.std() + 1e-10)
        scores_normalized = scores_normalized.clip(-2, 2) / 2  # -> [-1, 1]

        signals = [
            AlphaSignal(
                ticker=t,
                raw_score=float(s),
                llm_adjusted_score=float(s),
                confidence=0.6,
                rationale="quant_only",
                component_scores={
                    "technical": self._technical_scores.get(t, 0.0),
                    "factor": self._get_factor_composite(t),
                    "sentiment": self._sentiment_scores.get(t, 0.0),
                    "fundamental": self._fundamental_scores.get(t, 0.0),
                },
            )
            for t, s in scores_normalized.items()
        ]

        confidence = min(len([s for s in signals if abs(s.raw_score) > 0.3]) / max(len(signals), 1), 1.0)

        return {"signals": signals, "confidence": confidence}

    async def llm_review(self, quant_output: dict[str, Any]) -> dict[str, Any]:
        signals: list[AlphaSignal] = quant_output.get("signals", [])
        if not signals:
            return quant_output

        signals_sorted = sorted(signals, key=lambda s: abs(s.raw_score), reverse=True)
        top_candidates = signals_sorted[:10]  # review top 10 by magnitude

        candidates_json = [
            {
                "ticker": s.ticker,
                "raw_score": round(s.raw_score, 3),
                "components": {k: round(v, 3) for k, v in s.component_scores.items()},
                "recent_news": self._latest_news.get(s.ticker, "No recent news"),
            }
            for s in top_candidates
        ]

        user_prompt = f"""Current regime: {self._current_regime}
Macro overlay: risk_on={self._macro_overlay.get('risk_on_score', 0):.2f}

Review these alpha candidates and adjust scores where qualitative factors matter:

{json.dumps(candidates_json, indent=2)}

For each ticker, provide adjusted_score (-1 to +1), confidence (0-1), and rationale.
Focus on: earnings risk, crowding, traps, macro coherence.
"""

        try:
            review = await self.think_structured(_SYSTEM, user_prompt, LLMAlphaReview)

            review_map = {r["ticker"]: r for r in review.reviews if "ticker" in r}

            for sig in signals:
                if sig.ticker in review_map:
                    r = review_map[sig.ticker]
                    sig.llm_adjusted_score = float(r.get("adjusted_score", sig.raw_score))
                    sig.confidence = float(r.get("confidence", sig.confidence))
                    sig.rationale = r.get("rationale", "")

        except Exception as e:
            self._logger.warning("LLM alpha review failed: %s", e)

        return {"signals": signals, "confidence": quant_output.get("confidence", 0.6)}

    def _get_factor_composite(self, ticker: str) -> float:
        factor_weights = {
            "momentum": 0.25,
            "quality": 0.25,
            "value": 0.20,
            "low_vol": 0.15,
            "profitability": 0.15,
        }
        composite = 0.0
        weight_sum = 0.0
        for factor, w in factor_weights.items():
            factor_data = self._factor_scores.get(factor, {})
            if ticker in factor_data:
                composite += factor_data[ticker] * w
                weight_sum += w
        return composite / weight_sum if weight_sum > 0 else 0.0

    def add_news(self, ticker: str, headline: str) -> None:
        self._latest_news[ticker] = headline
