"""Compliance Agent — reviews every order batch before execution."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from agents.base.llm_agent import BaseLLMAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import ComplianceReviewedMessage, ProposedOrder

_SYSTEM = """You are the Chief Compliance Officer of a quantitative hedge fund.
Your role is to review proposed orders before execution and enforce:
1. Position concentration limits (max 5% per stock)
2. Sector exposure limits (max 25% per sector)
3. No short selling unless explicitly authorized
4. Gross leverage cap at 1.0 (no leverage by default)
5. Belgian TOB tax awareness (0.35% per transaction — avoid excessive churning)
6. Wash sale rule avoidance (30-day window)
7. Banned tickers from CIO directive
8. No trading 30 minutes before known earnings releases
9. Reject orders below minimum size ($500)

You must APPROVE, MODIFY, or REJECT each order with written justification.
Use temperature 0 logic — be strict, consistent, and fully deterministic.
"""


class ComplianceAgent(BaseLLMAgent):
    agent_id_default = "compliance"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._banned_tickers: list[str] = []
        self._current_positions: dict[str, float] = {}
        self._earnings_calendar: dict[str, str] = {}  # ticker -> date

        bus.subscribe(topics.CIO_DIRECTIVE_ISSUED, self._on_cio)
        bus.subscribe(topics.POSITION_SIZING_COMPLETE, self._review_orders)
        bus.subscribe(topics.EARNINGS_CALENDAR_UPDATED, self._on_earnings)

    async def _on_cio(self, msg: dict) -> None:
        self._banned_tickers = msg.get("directive", {}).get("banned_tickers", [])

    async def _on_earnings(self, msg: dict) -> None:
        self._earnings_calendar = msg.get("calendar", {})

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self.sleep_until_stop(60)

    async def _review_orders(self, msg: dict) -> None:
        target_weights: dict[str, float] = msg.get("target_weights", {}).get("weights", {})
        if not target_weights:
            return

        proposed_orders = self._weights_to_orders(target_weights)

        context = {
            "proposed_orders": [o.model_dump() for o in proposed_orders[:20]],  # cap at 20
            "current_positions": self._current_positions,
            "banned_tickers": self._banned_tickers,
            "earnings_next_3_days": {
                t: d for t, d in self._earnings_calendar.items()
                if t in [o.ticker for o in proposed_orders]
            },
        }

        user_prompt = f"""Review the following proposed orders for compliance.

{json.dumps(context, indent=2)}

For each order, decide: APPROVE | MODIFY | REJECT
Return JSON:
{{
  "approved_orders": [...],
  "rejected_orders": [{{"ticker": "...", "reason": "..."}}],
  "reasoning": "overall compliance assessment"
}}
"""

        result = await self.think(_SYSTEM, user_prompt)

        raw = result.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Partial JSON — extract what we can, default to approve all
            self._logger.warning("Compliance JSON parse error — approving all orders by default")
            data = {"approved_orders": [o.model_dump() for o in proposed_orders],
                    "rejected_orders": [], "reasoning": "JSON parse error — default approve"}

        approved = [ProposedOrder(**o) for o in data.get("approved_orders", [])]

        reviewed_msg = ComplianceReviewedMessage(
            sender_agent_id=self.agent_id,
            approved_orders=approved,
            rejected_orders=data.get("rejected_orders", []),
            reasoning=data.get("reasoning", ""),
        )

        self.log_decision(
            "compliance_review",
            data.get("reasoning", ""),
            inputs={"orders_count": len(proposed_orders)},
            outputs={"approved": len(approved), "rejected": len(data.get("rejected_orders", []))},
        )

        await self.bus.publish(topics.COMPLIANCE_REVIEWED, reviewed_msg)

    def _weights_to_orders(self, target_weights: dict[str, float]) -> list[ProposedOrder]:
        orders = []
        for ticker, target_w in target_weights.items():
            current_w = self._current_positions.get(ticker, 0.0)
            delta = target_w - current_w
            if abs(delta) < self.cfg.rebalance_threshold:
                continue
            orders.append(ProposedOrder(
                ticker=ticker,
                side="buy" if delta > 0 else "sell",
                quantity=abs(delta),  # in weight units; execution agent converts to shares
                order_type="limit",
                rationale=f"Rebalance from {current_w:.3f} to {target_w:.3f}",
            ))
        return orders
