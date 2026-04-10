"""Macro Interpretation Agent — translates FRED data into investment themes."""
from __future__ import annotations

import json
from pydantic import BaseModel

from agents.base.llm_agent import BaseLLMAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import MacroOverlay, MacroUpdatedMessage

_SYSTEM = """You are a macroeconomic strategist at a quantitative hedge fund.
Analyze raw economic data and translate it into actionable investment themes.
Think step by step. Be specific about sector implications.
Risk-on means: overweight equities, cyclicals, tech.
Risk-off means: defensive sectors, cash, utilities, healthcare.
"""


class MacroAgent(BaseLLMAgent):
    agent_id_default = "macro"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._latest_macro: dict = {}
        bus.subscribe(topics.DATA_UPDATED, self._on_data_updated)

    async def _on_data_updated(self, msg: dict) -> None:
        if msg.get("data_type") == "macro":
            await self._analyze()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if self._latest_macro:
                await self._analyze()
            await self.sleep_until_stop(3600)  # daily refresh; also triggered by data update

    async def _analyze(self) -> None:
        if not self._latest_macro:
            return

        user_prompt = f"""Analyze this macro data and produce an investment overlay.

MACRO DATA:
{json.dumps(self._latest_macro, indent=2)}

Produce a MacroOverlay JSON:
{{
  "risk_on_score": float (-1=full risk-off, +1=full risk-on),
  "sector_biases": {{"XLK": float, "XLF": float, ...}},  // -1 to +1 per sector
  "duration_bias": float,  // -1=short duration preferred, +1=long duration
  "inflation_regime": "deflation|low_inflation|moderate_inflation|high_inflation",
  "narrative": "2-3 sentence macro thesis"
}}
"""

        overlay = await self.think_structured(_SYSTEM, user_prompt, MacroOverlay)

        msg = MacroUpdatedMessage(sender_agent_id=self.agent_id, overlay=overlay)
        await self.bus.publish(topics.MACRO_UPDATED, msg)
        self._logger.info("Macro overlay: risk_on=%.2f | %s", overlay.risk_on_score, overlay.inflation_regime)

    def update_macro_data(self, data: dict) -> None:
        self._latest_macro = data
