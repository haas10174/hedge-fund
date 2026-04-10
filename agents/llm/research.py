"""Fundamental Research Agent — Piotroski F-score, Beneish M-score, LLM quality tier."""
from __future__ import annotations

import asyncio
import json
from pydantic import BaseModel
from typing import Any

from agents.base.llm_agent import BaseLLMAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import FundamentalSignal, FundamentalsUpdatedMessage

_SYSTEM = """You are a fundamental equity analyst at a quantitative hedge fund.
Assess stocks based on: earnings quality, balance sheet strength, valuation vs. sector,
management commentary, growth trajectory, and competitive moat.
You are rigorous and contrarian — identify value traps and momentum traps.
Score each stock -1 (avoid) to +1 (strong buy) from a fundamental perspective.
Tier A = top quality (strong moat, clean balance sheet), B = average, C = avoid.
"""


class ResearchOutput(BaseModel):
    ticker: str
    score: float
    tier: str
    key_strengths: list[str]
    key_risks: list[str]
    rationale: str


class ResearchAgent(BaseLLMAgent):
    agent_id_default = "research"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._pending_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                ticker_data = await asyncio.wait_for(self._pending_queue.get(), timeout=60)
                await self._analyze_ticker(ticker_data)
            except asyncio.TimeoutError:
                continue

    def queue_analysis(self, ticker_data: dict[str, Any]) -> None:
        self._pending_queue.put_nowait(ticker_data)

    async def run_batch(self, tickers_data: list[dict[str, Any]]) -> None:
        signals = []
        for td in tickers_data:
            sig = await self._analyze_ticker(td, publish=False)
            if sig:
                signals.append(sig)
        if signals:
            msg = FundamentalsUpdatedMessage(sender_agent_id=self.agent_id, signals=signals)
            await self.bus.publish(topics.FUNDAMENTALS_UPDATED, msg)

    async def _analyze_ticker(
        self, ticker_data: dict[str, Any], publish: bool = True
    ) -> FundamentalSignal | None:
        ticker = ticker_data.get("ticker", "UNKNOWN")

        piotroski = self._compute_piotroski(ticker_data)
        beneish = self._compute_beneish(ticker_data)

        user_prompt = f"""Analyze {ticker} fundamentals.

QUANTITATIVE SCORES:
- Piotroski F-Score: {piotroski}/9 (>7=strong, <3=weak)
- Beneish M-Score: {beneish:.2f} (<-2.22=not manipulator, >-2.22=possible manipulation)

FINANCIAL DATA:
{json.dumps(ticker_data, indent=2, default=str)}

Produce a ResearchOutput JSON for {ticker}.
"""

        try:
            output = await self.think_structured(_SYSTEM, user_prompt, ResearchOutput)
        except Exception as e:
            self._logger.warning("Research failed for %s: %s", ticker, e)
            return None

        sig = FundamentalSignal(
            ticker=ticker,
            score=output.score,
            tier=output.tier,
            piotroski_f=piotroski,
            beneish_m=beneish,
            rationale=output.rationale,
        )

        if publish:
            msg = FundamentalsUpdatedMessage(sender_agent_id=self.agent_id, signals=[sig])
            await self.bus.publish(topics.FUNDAMENTALS_UPDATED, msg)

        self.log_decision(f"research_{ticker}", output.rationale[:200])
        return sig

    @staticmethod
    def _compute_piotroski(data: dict) -> int:
        """Piotroski F-Score: 9 binary signals (0-9)."""
        score = 0
        # Profitability
        if data.get("roa", 0) > 0: score += 1
        if data.get("operating_cash_flow", 0) > 0: score += 1
        if data.get("roa_change", 0) > 0: score += 1
        if data.get("accruals", 1) < 0: score += 1  # CFO > net income
        # Leverage / Liquidity
        if data.get("leverage_change", 1) < 0: score += 1  # lower leverage = good
        if data.get("current_ratio_change", 0) > 0: score += 1
        if data.get("shares_issued", 1) <= 0: score += 1  # no dilution
        # Operating Efficiency
        if data.get("gross_margin_change", 0) > 0: score += 1
        if data.get("asset_turnover_change", 0) > 0: score += 1
        return score

    @staticmethod
    def _compute_beneish(data: dict) -> float:
        """Beneish M-Score: earnings manipulation detector. Below -2.22 = clean."""
        try:
            dsri = data.get("dsri", 1.0)   # Days Sales Receivable Index
            gmi = data.get("gmi", 1.0)     # Gross Margin Index
            aqi = data.get("aqi", 1.0)     # Asset Quality Index
            sgi = data.get("sgi", 1.0)     # Sales Growth Index
            depi = data.get("depi", 1.0)   # Depreciation Index
            sgai = data.get("sgai", 1.0)   # SGA Index
            lvgi = data.get("lvgi", 1.0)   # Leverage Index
            tata = data.get("tata", 0.0)   # Total Accruals to Total Assets

            m = (-4.84 + 0.92 * dsri + 0.528 * gmi + 0.404 * aqi +
                 0.892 * sgi + 0.115 * depi - 0.172 * sgai +
                 4.679 * tata - 0.327 * lvgi)
            return m
        except Exception:
            return -3.0  # assume clean if data missing
