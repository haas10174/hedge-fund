"""Agent log repository — audit trail van alle agent beslissingen."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import AgentLog


class AgentLogRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def log(
        self,
        agent_id: str,
        action: str,
        reasoning: str = "",
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        llm_cost: float = 0.0,
    ) -> AgentLog:
        entry = AgentLog(
            agent_id=agent_id,
            action=action,
            reasoning=reasoning[:1000] if reasoning else "",
            inputs=inputs,
            outputs=outputs,
            llm_cost=llm_cost,
            created_at=datetime.utcnow(),
        )
        self._s.add(entry)
        await self._s.flush()
        return entry

    async def get_recent(
        self,
        agent_id: str | None = None,
        hours: int = 24,
        limit: int = 100,
    ) -> list[AgentLog]:
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        q = select(AgentLog).where(AgentLog.created_at >= cutoff)
        if agent_id:
            q = q.where(AgentLog.agent_id == agent_id)
        q = q.order_by(AgentLog.created_at.desc()).limit(limit)
        result = await self._s.execute(q)
        return list(result.scalars().all())

    async def daily_llm_cost(self) -> float:
        today = datetime.utcnow().date()
        result = await self._s.execute(
            select(func.sum(AgentLog.llm_cost)).where(
                func.date(AgentLog.created_at) == str(today)
            )
        )
        return float(result.scalar() or 0.0)
