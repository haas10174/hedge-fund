"""BaseAgent ABC — all agents inherit from this."""
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from config.constants import AgentStatus
from config.settings import Settings, settings
from messaging.bus import MessageBus

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    def __init__(
        self,
        agent_id: str,
        bus: MessageBus,
        cfg: Settings | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.bus = bus
        self.cfg = cfg or settings
        self.status = AgentStatus.STARTING
        self._stop_event = asyncio.Event()
        self._logger = logging.getLogger(f"agent.{agent_id}")

    # ─── Lifecycle ────────────────────────────────────────────────

    async def setup(self) -> None:
        """Called once before run(). Override for init work."""
        pass

    @abstractmethod
    async def run(self) -> None:
        """Main agent loop. Must respect self._stop_event."""
        ...

    async def teardown(self) -> None:
        """Called after run() exits. Override for cleanup."""
        pass

    async def start(self) -> None:
        try:
            await self.setup()
            self.status = AgentStatus.RUNNING
            self._logger.info("Agent started")
            await self.run()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.status = AgentStatus.ERROR
            self._logger.exception("Agent crashed: %s", e)
        finally:
            await self.teardown()
            self.status = AgentStatus.STOPPED
            self._logger.info("Agent stopped")

    def stop(self) -> None:
        self._stop_event.set()

    # ─── Helpers ──────────────────────────────────────────────────

    def log_decision(
        self,
        action: str,
        reasoning: str,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
    ) -> None:
        self._logger.info(
            "DECISION | action=%s | reasoning=%s | inputs=%s | outputs=%s",
            action,
            reasoning[:200],
            str(inputs)[:200] if inputs else "",
            str(outputs)[:200] if outputs else "",
        )

    async def sleep_until_stop(self, seconds: float) -> bool:
        """Sleep for `seconds`, return True if stop was requested."""
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
            return True
        except asyncio.TimeoutError:
            return False
