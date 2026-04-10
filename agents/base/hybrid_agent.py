"""BaseHybridAgent — runs quant stage first, then LLM review stage."""
from __future__ import annotations

import asyncio
import logging
from abc import abstractmethod
from datetime import datetime, timedelta
from typing import Any

from agents.base.llm_agent import BaseLLMAgent
from agents.base.quant_agent import BaseQuantAgent
from config.settings import Settings
from messaging.bus import MessageBus

logger = logging.getLogger(__name__)


class BaseHybridAgent(BaseLLMAgent, BaseQuantAgent):
    """
    Two-stage hybrid agent:
      Stage 1: compute_quant_signals()  — pure numpy/pandas
      Stage 2: llm_review()             — Claude API (rate-limited)

    LLM is invoked only when:
      - cadence_minutes has elapsed, OR
      - quant confidence < llm_confidence_threshold, OR
      - regime changed
    """

    llm_confidence_threshold: float = 0.5

    def __init__(self, agent_id: str, bus: MessageBus, cfg: Settings | None = None) -> None:
        BaseLLMAgent.__init__(self, agent_id, bus, cfg)
        self._last_llm_call: datetime | None = None
        self._current_regime: str = "unknown"

    def _should_invoke_llm(self, quant_confidence: float, regime_changed: bool = False) -> bool:
        if regime_changed:
            return True
        if quant_confidence < self.llm_confidence_threshold:
            return True
        if self._last_llm_call is None:
            return True
        elapsed = (datetime.utcnow() - self._last_llm_call).total_seconds() / 60
        return elapsed >= self.cfg.llm_cadence_minutes

    @abstractmethod
    async def compute_quant_signals(self) -> dict[str, Any]:
        """Return dict with at minimum: 'signals', 'confidence' (float 0-1)."""
        ...

    @abstractmethod
    async def llm_review(self, quant_output: dict[str, Any]) -> dict[str, Any]:
        """Receive quant output, return enriched/adjusted output."""
        ...

    async def run_pipeline(self) -> dict[str, Any]:
        quant_output = await self.compute_quant_signals()
        confidence = quant_output.get("confidence", 1.0)

        if self._should_invoke_llm(confidence):
            try:
                result = await self.llm_review(quant_output)
                self._last_llm_call = datetime.utcnow()
                return result
            except Exception as e:
                self._logger.warning("LLM review failed, using quant-only output: %s", e)

        return quant_output
