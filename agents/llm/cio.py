"""CIO Agent — strategic allocations, risk budget, investment thesis."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from agents.base.llm_agent import BaseLLMAgent
from messaging import topics
from messaging.schemas import CIODirective, CIODirectiveIssuedMessage
from messaging.bus import MessageBus

_SYSTEM = """You are the Chief Investment Officer of a quantitative hedge fund.
Your role is to set strategic direction, sector allocations, factor tilts, and risk budget.
You integrate macro regime analysis, factor model outputs, sentiment signals, and risk snapshots.
Be decisive, quantitative, and concise. All allocations must sum to 1.0.
You manage US equities only. Think in terms of expected risk-adjusted return.
"""


class CIOAgent(BaseLLMAgent):
    agent_id_default = "cio"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._latest_inputs: dict[str, Any] = {}

        bus.subscribe(topics.REGIME_DETECTED, self._on_regime)
        bus.subscribe(topics.MACRO_UPDATED, self._on_macro)
        bus.subscribe(topics.FACTOR_SCORES_UPDATED, self._on_factors)
        bus.subscribe(topics.RISK_SNAPSHOT, self._on_risk)

    async def _on_regime(self, msg: dict) -> None:
        self._latest_inputs["regime"] = msg.get("payload", {})

    async def _on_macro(self, msg: dict) -> None:
        self._latest_inputs["macro"] = msg.get("overlay", {})

    async def _on_factors(self, msg: dict) -> None:
        self._latest_inputs["factors"] = msg.get("exposures", {})

    async def _on_risk(self, msg: dict) -> None:
        self._latest_inputs["risk"] = msg

    async def run(self) -> None:
        """Runs twice daily: pre-market (08:30 ET) and post-close (16:30 ET)."""
        while not self._stop_event.is_set():
            if len(self._latest_inputs) >= 2:
                await self._issue_directive()
            await self.sleep_until_stop(4 * 3600)  # every 4h, scheduler triggers at right times

    async def _issue_directive(self) -> None:
        context = json.dumps(self._latest_inputs, indent=2, default=str)

        user_prompt = f"""Based on the following market data, issue your strategic directive for today.

INPUTS:
{context}

Produce a CIO Directive with:
1. sector_allocations: dict mapping sector ETF (XLK, XLF, etc.) to target weight (sum=1.0)
2. risk_budget: float (0-1, fraction of max drawdown budget to deploy)
3. banned_tickers: list of tickers to avoid today (earnings risk, regulatory, etc.)
4. factor_tilts: dict mapping factor name to tilt strength (-1 to +1)
5. thesis: 2-3 sentence investment narrative
6. confidence: float (0-1)
"""

        directive = await self.think_structured(
            _SYSTEM, user_prompt, CIODirective, use_extended_thinking=True
        )

        msg = CIODirectiveIssuedMessage(
            sender_agent_id=self.agent_id,
            directive=directive,
        )

        self.log_decision(
            "cio_directive",
            directive.thesis,
            inputs=self._latest_inputs,
            outputs=directive.model_dump(),
        )

        await self.bus.publish(topics.CIO_DIRECTIVE_ISSUED, msg)
        self._logger.info("CIO directive issued: %s", directive.thesis[:100])
