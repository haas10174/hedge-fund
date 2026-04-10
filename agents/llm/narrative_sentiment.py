"""Narrative Sentiment Agent — Claude synthesizes news narrative beyond raw FinBERT."""
from __future__ import annotations

import json
from pydantic import BaseModel

from agents.base.llm_agent import BaseLLMAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SentimentSignal, SentimentUpdatedMessage

_SYSTEM = """You are a market sentiment analyst at a quantitative hedge fund.
You analyze news articles and media narratives to assess investor sentiment.
You detect: irony, contrarianism, already-priced-in sentiment, credibility of sources.
Sentiment is NOT just positive/negative text — it is whether the news will MOVE the stock.
Key question: Is this news already priced in? Is the source credible? Is this a trend or one-off?
Score: -1 = very bearish catalyst, 0 = neutral/priced-in, +1 = strong positive catalyst.
"""


class NarrativeSentimentOutput(BaseModel):
    ticker: str
    llm_score: float           # -1 to +1
    is_priced_in: bool
    source_credibility: float  # 0 to 1
    thematic_tags: list[str]
    narrative_summary: str


class NarrativeSentimentAgent(BaseLLMAgent):
    agent_id_default = "narrative_sentiment"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._pending_articles: dict[str, list[dict]] = {}  # ticker -> articles

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._pending_articles:
                await self._process_batch()
            await self.sleep_until_stop(15 * 60)  # every 15 min

    def add_articles(self, ticker: str, articles: list[dict]) -> None:
        if ticker not in self._pending_articles:
            self._pending_articles[ticker] = []
        self._pending_articles[ticker].extend(articles)

    async def _process_batch(self) -> None:
        tickers = list(self._pending_articles.keys())[:10]  # process 10 at a time
        signals = []

        for ticker in tickers:
            articles = self._pending_articles.pop(ticker, [])
            if not articles:
                continue

            snippets = "\n\n".join([
                f"[{a.get('source', '?')} | {a.get('published_at', '?')}]\n"
                f"Title: {a.get('title', '')}\n"
                f"Excerpt: {a.get('description', '')[:300]}"
                for a in articles[:5]
            ])

            user_prompt = f"""Analyze sentiment for {ticker} from these news articles.

{snippets}

Produce a NarrativeSentimentOutput JSON for {ticker}.
"""
            try:
                output = await self.think_structured(_SYSTEM, user_prompt, NarrativeSentimentOutput)
                signals.append(SentimentSignal(
                    ticker=ticker,
                    finbert_score=0.0,  # filled by sentiment aggregator
                    llm_score=output.llm_score,
                    combined_score=output.llm_score,
                    article_count=len(articles),
                    thematic_tags=output.thematic_tags,
                    narrative_summary=output.narrative_summary,
                ))
            except Exception as e:
                self._logger.warning("Narrative sentiment failed for %s: %s", ticker, e)

        if signals:
            msg = SentimentUpdatedMessage(sender_agent_id=self.agent_id, signals=signals)
            await self.bus.publish(topics.SENTIMENT_UPDATED, msg)
