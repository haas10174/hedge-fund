"""Position Sizer — Kelly Criterion sizing + LLM discretionary review."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agents.base.hybrid_agent import BaseHybridAgent
from messaging import topics
from messaging.bus import MessageBus


class SizingAdjustment(BaseModel):
    ticker: str
    haircut_pct: float  # 0 = no change, 0.5 = reduce 50%, 1.0 = zero out
    reason: str


class SizingReview(BaseModel):
    adjustments: list[SizingAdjustment]
    rationale: str


_SYSTEM = """You are a portfolio risk manager reviewing proposed position sizes.
Your goal is to prevent oversizing and identify hidden risks.
Apply a haircut_pct (0.0 to 1.0 fraction, NOT percentage) where needed:
  0.0 = no change, 0.25 = reduce by 25%, 0.5 = reduce by 50%, 1.0 = zero out.
Flag: pre-earnings positions, crowded trades, illiquid names, correlated clusters.
"""


class PositionSizerAgent(BaseHybridAgent):
    agent_id_default = "position_sizer"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._alpha_signals: dict[str, float] = {}
        self._returns: pd.DataFrame | None = None
        self._earnings_calendar: dict[str, str] = {}

        # Luister op WIN_RATE_FILTERED_ALPHA ipv ALPHA_GENERATED
        # Alleen high-conviction signalen (gefilterd door WinRateOptimizer) bereiken de sizer
        bus.subscribe(topics.WIN_RATE_FILTERED_ALPHA, self._on_alpha)
        bus.subscribe(topics.EARNINGS_CALENDAR_UPDATED, self._on_earnings)

    async def _on_alpha(self, msg: dict) -> None:
        sigs = msg.get("signals", [])
        self._alpha_signals = {s["ticker"]: s["llm_adjusted_score"] for s in sigs}
        result = await self.run_pipeline()
        # Result is forwarded to portfolio optimizer via alpha signal update

    async def _on_earnings(self, msg: dict) -> None:
        self._earnings_calendar = msg.get("calendar", {})

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self.sleep_until_stop(300)

    def update_returns(self, returns: pd.DataFrame) -> None:
        self._returns = returns

    async def compute_quant_signals(self) -> dict[str, Any]:
        import numpy as np
        sizes: dict[str, float] = {}

        for ticker, alpha_score in self._alpha_signals.items():
            if alpha_score <= 0:
                continue
            kelly = self._kelly_size(ticker, alpha_score)
            sizes[ticker] = kelly

        return {"sizes": sizes, "confidence": 0.7}

    async def llm_review(self, quant_output: dict[str, Any]) -> dict[str, Any]:
        sizes: dict[str, float] = quant_output.get("sizes", {})
        if not sizes:
            return quant_output

        from datetime import date, timedelta
        today = date.today()
        earnings_soon = {
            t: d for t, d in self._earnings_calendar.items()
            if t in sizes
        }

        user_prompt = f"""Review these proposed position sizes (as portfolio weights):

{json.dumps({t: round(s, 4) for t, s in sizes.items()}, indent=2)}

Earnings coming up:
{json.dumps(earnings_soon, indent=2)}

Apply haircuts where appropriate. Return SizingReview JSON.
"""

        try:
            review = await self.think_structured(_SYSTEM, user_prompt, SizingReview)
            for adj in review.adjustments:
                if adj.ticker in sizes:
                    # Normalize: LLM may return 0-100 (pct) or 0-1 (fraction)
                    haircut = adj.haircut_pct
                    if haircut > 1.0:
                        haircut = haircut / 100.0
                    haircut = max(0.0, min(1.0, haircut))
                    sizes[adj.ticker] *= (1 - haircut)
                    if haircut > 0:
                        self._logger.info(
                            "SIZE HAIRCUT %s: -%.0f%% (%s)",
                            adj.ticker, adj.haircut_pct * 100, adj.reason,
                        )
        except Exception as e:
            self._logger.warning("LLM size review failed: %s", e)

        return {"sizes": sizes, "confidence": 0.8}

    def _kelly_size(self, ticker: str, alpha_score: float) -> float:
        """Fractional Kelly position size."""
        p_win = 0.5 + alpha_score * 0.25  # alpha -> win probability
        win_return = 0.03
        loss_return = -0.02
        if loss_return == 0:
            return 0.0
        kelly = (p_win / abs(loss_return)) - ((1 - p_win) / win_return)
        kelly = max(0.0, kelly) * self.cfg.kelly_fraction
        return min(kelly, self.cfg.max_position_pct)
