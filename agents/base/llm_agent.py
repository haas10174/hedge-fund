"""BaseLLMAgent — Claude API wrapper with retries, cost tracking, structured output."""
from __future__ import annotations

import logging
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base.agent import BaseAgent
from config.settings import Settings
from messaging.bus import MessageBus

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_COST_PER_INPUT_TOKEN = 3e-6    # claude-sonnet-4-6 input
_COST_PER_OUTPUT_TOKEN = 15e-6  # claude-sonnet-4-6 output


class LLMResponse(BaseModel):
    content: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    thinking: str | None = None


class BaseLLMAgent(BaseAgent):
    MODEL = "claude-sonnet-4-6"

    def __init__(self, agent_id: str, bus: MessageBus, cfg: Settings | None = None) -> None:
        super().__init__(agent_id, bus, cfg)
        self._client = anthropic.AsyncAnthropic(api_key=self.cfg.anthropic_api_key)
        self._daily_cost: float = 0.0
        self._daily_cost_date: str = ""

    # ─── Core Think ───────────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def think(
        self,
        system_prompt: str,
        user_prompt: str,
        use_extended_thinking: bool = False,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        from datetime import date
        today = date.today().isoformat()
        if self._daily_cost_date != today:
            self._daily_cost = 0.0
            self._daily_cost_date = today

        if self._daily_cost >= self.cfg.llm_max_daily_cost_usd:
            raise RuntimeError(
                f"Daily LLM cost limit ${self.cfg.llm_max_daily_cost_usd} reached"
            )

        kwargs: dict[str, Any] = {
            "model": self.MODEL,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }

        if use_extended_thinking:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.cfg.llm_thinking_budget,
            }
            kwargs["max_tokens"] = max(max_tokens, self.cfg.llm_thinking_budget + 1024)

        response = await self._client.messages.create(**kwargs)

        thinking_text = None
        content_text = ""
        for block in response.content:
            if block.type == "thinking":
                thinking_text = block.thinking
            elif block.type == "text":
                content_text = block.text

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        cost = (input_tokens * _COST_PER_INPUT_TOKEN) + (output_tokens * _COST_PER_OUTPUT_TOKEN)
        self._daily_cost += cost

        self._logger.debug(
            "LLM call: %d+%d tokens, $%.4f (daily total $%.4f)",
            input_tokens, output_tokens, cost, self._daily_cost,
        )

        return LLMResponse(
            content=content_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            thinking=thinking_text,
        )

    async def think_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[T],
        use_extended_thinking: bool = False,
    ) -> T:
        """Think and parse the response into a Pydantic model via JSON."""
        import json

        schema_str = output_schema.model_json_schema()
        augmented_prompt = (
            f"{user_prompt}\n\n"
            f"Respond with a valid JSON object matching this schema:\n"
            f"```json\n{json.dumps(schema_str, indent=2)}\n```\n"
            f"Output ONLY the JSON — no markdown fences, no explanation."
        )

        response = await self.think(
            system_prompt,
            augmented_prompt,
            use_extended_thinking=use_extended_thinking,
        )

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]

        data = json.loads(raw)
        return output_schema.model_validate(data)
