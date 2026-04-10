"""Sentiment Aggregator — FinBERT local inference + Claude synthesis + time-weighted fusion."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from agents.base.hybrid_agent import BaseHybridAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SentimentSignal, SentimentUpdatedMessage


class SentimentAggregatorAgent(BaseHybridAgent):
    agent_id_default = "sentiment_aggregator"

    # Exponential decay half-lives
    NEWS_HALFLIFE_HOURS = 6
    ANALYST_HALFLIFE_HOURS = 24

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._article_buffer: list[dict[str, Any]] = []  # {ticker, score, timestamp, source}
        self._finbert = None

    async def setup(self) -> None:
        await self._load_finbert()

    async def _load_finbert(self) -> None:
        try:
            from transformers import pipeline
            self._finbert = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                device=-1,  # CPU
                truncation=True,
                max_length=512,
            )
            self._logger.info("FinBERT loaded")
        except Exception as e:
            self._logger.warning("FinBERT not available: %s — using TextBlob fallback", e)

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._article_buffer:
                result = await self.run_pipeline()
                signals = result.get("signals", [])
                if signals:
                    msg = SentimentUpdatedMessage(
                        sender_agent_id=self.agent_id,
                        signals=signals,
                    )
                    await self.bus.publish(topics.SENTIMENT_UPDATED, msg)
            await self.sleep_until_stop(15 * 60)

    def add_articles(self, articles: list[dict[str, Any]]) -> None:
        for a in articles:
            a.setdefault("timestamp", datetime.utcnow().isoformat())
            self._article_buffer.append(a)

    # ─── Stage 1: FinBERT scoring ─────────────────────────────────

    async def compute_quant_signals(self) -> dict[str, Any]:
        articles = self._article_buffer.copy()
        self._article_buffer.clear()

        if not articles:
            return {"signals": [], "confidence": 0.0, "articles": []}

        scored = []
        for article in articles:
            score = await self._finbert_score(article.get("text", "") or article.get("title", ""))
            scored.append({**article, "finbert_score": score})

        # Time-weighted aggregation per ticker
        ticker_scores: dict[str, list[tuple[float, float]]] = {}
        now = datetime.utcnow()

        for a in scored:
            ticker = a.get("ticker")
            if not ticker:
                continue
            try:
                ts = datetime.fromisoformat(a["timestamp"])
            except Exception:
                ts = now
            age_hours = (now - ts).total_seconds() / 3600
            halflife = self.NEWS_HALFLIFE_HOURS
            weight = np.exp(-np.log(2) * age_hours / halflife)

            if ticker not in ticker_scores:
                ticker_scores[ticker] = []
            ticker_scores[ticker].append((a["finbert_score"], weight))

        signals = []
        for ticker, score_weights in ticker_scores.items():
            scores = [s for s, _ in score_weights]
            weights = [w for _, w in score_weights]
            weighted_score = float(np.average(scores, weights=weights))
            signals.append(SentimentSignal(
                ticker=ticker,
                finbert_score=weighted_score,
                llm_score=None,
                combined_score=weighted_score,
                article_count=len(scores),
            ))

        high_confidence = sum(1 for s in signals if abs(s.finbert_score) > 0.4)
        confidence = high_confidence / max(len(signals), 1)

        return {"signals": signals, "confidence": confidence, "articles": scored}

    # ─── Stage 2: Claude synthesis for high-relevance articles ────

    async def llm_review(self, quant_output: dict[str, Any]) -> dict[str, Any]:
        import json
        signals: list[SentimentSignal] = quant_output.get("signals", [])
        articles: list[dict] = quant_output.get("articles", [])

        high_relevance = [a for a in articles if abs(a.get("finbert_score", 0)) > 0.4]
        if not high_relevance:
            return quant_output

        by_ticker: dict[str, list[dict]] = {}
        for a in high_relevance[:20]:
            t = a.get("ticker", "UNKNOWN")
            by_ticker.setdefault(t, []).append(a)

        from agents.llm.narrative_sentiment import NarrativeSentimentAgent
        # We don't want a full agent instance — just use the think method directly
        _SYSTEM = """You are a market sentiment analyst. Given news articles and their FinBERT scores,
        determine if the sentiment will actually move the stock price or is already priced in.
        Adjust the combined_score accordingly."""

        adjusted: dict[str, float] = {}
        for ticker, arts in by_ticker.items():
            snippets = "\n".join([
                f"[FinBERT={a['finbert_score']:.2f}] {a.get('title', '')}"
                for a in arts[:3]
            ])
            user_prompt = f"""Ticker: {ticker}
Articles (with FinBERT scores):
{snippets}

Is this sentiment already priced in? Adjust combined_score (-1 to +1) and output JSON:
{{"ticker": "{ticker}", "combined_score": float, "is_priced_in": bool, "rationale": "..."}}"""

            try:
                resp = await self.think(_SYSTEM, user_prompt, max_tokens=256)
                import json as _json
                raw = resp.content.strip().strip("```json").strip("```").strip()
                data = _json.loads(raw)
                adjusted[ticker] = float(data.get("combined_score", 0))
            except Exception:
                pass

        # Merge LLM adjustments
        for sig in signals:
            if sig.ticker in adjusted:
                sig.llm_score = adjusted[sig.ticker]
                sig.combined_score = sig.finbert_score * 0.4 + adjusted[sig.ticker] * 0.6

        return {"signals": signals, "confidence": quant_output.get("confidence", 0.5)}

    async def _finbert_score(self, text: str) -> float:
        if not text:
            return 0.0
        if self._finbert is None:
            return self._textblob_score(text)
        try:
            result = self._finbert(text[:512])[0]
            label = result["label"].lower()
            score = result["score"]
            if label == "positive":
                return score
            elif label == "negative":
                return -score
            return 0.0
        except Exception:
            return self._textblob_score(text)

    @staticmethod
    def _textblob_score(text: str) -> float:
        try:
            from textblob import TextBlob
            return TextBlob(text).sentiment.polarity
        except Exception:
            return 0.0
