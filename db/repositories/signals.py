"""Signal repository — opslaan en ophalen van agent signalen."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import Signal


class SignalRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def save(
        self,
        ticker: str,
        agent_id: str,
        signal_type: str,
        value: float,
        confidence: float = 0.5,
        rationale: str = "",
        regime: str = "",
        metadata: dict | None = None,
    ) -> Signal:
        sig = Signal(
            ticker=ticker,
            agent_id=agent_id,
            signal_type=signal_type,
            value=value,
            confidence=confidence,
            rationale=rationale[:500] if rationale else "",
            regime=regime,
            metadata_=metadata or {},
            created_at=datetime.utcnow(),
        )
        self._s.add(sig)
        await self._s.flush()
        return sig

    async def save_many(self, signals: list[dict[str, Any]]) -> None:
        for s in signals:
            await self.save(**s)

    async def get_latest(
        self,
        ticker: str,
        agent_id: str | None = None,
        signal_type: str | None = None,
        lookback_hours: int = 24,
    ) -> list[Signal]:
        cutoff = datetime.utcnow() - timedelta(hours=lookback_hours)
        q = select(Signal).where(
            Signal.ticker == ticker,
            Signal.created_at >= cutoff,
        )
        if agent_id:
            q = q.where(Signal.agent_id == agent_id)
        if signal_type:
            q = q.where(Signal.signal_type == signal_type)
        q = q.order_by(Signal.created_at.desc()).limit(50)
        result = await self._s.execute(q)
        return list(result.scalars().all())

    async def get_composite_score(
        self,
        ticker: str,
        lookback_hours: int = 24,
    ) -> float:
        """Gewogen gemiddelde van alle recente signalen voor een ticker."""
        signals = await self.get_latest(ticker, lookback_hours=lookback_hours)
        if not signals:
            return 0.0
        weighted = sum(s.value * s.confidence for s in signals)
        total_conf = sum(s.confidence for s in signals)
        return weighted / total_conf if total_conf > 0 else 0.0

    async def cleanup_old(self, older_than_days: int = 30) -> int:
        cutoff = datetime.utcnow() - timedelta(days=older_than_days)
        result = await self._s.execute(
            delete(Signal).where(Signal.created_at < cutoff)
        )
        return result.rowcount
