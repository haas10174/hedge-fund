"""Trade + NAV repository."""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import NAVSnapshot, RebalanceLog, Trade


class TradeRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def save_trade(
        self,
        ticker: str,
        side: str,
        shares: int,
        price: float,
        commission: float = 0.0,
        tob_tax: float = 0.0,
        slippage: float = 0.0,
        broker_order_id: str = "",
        order_type: str = "limit",
    ) -> Trade:
        gross = shares * price
        net = gross + commission + tob_tax + slippage if side == "buy" \
            else gross - commission - tob_tax - abs(slippage)

        trade = Trade(
            ticker=ticker,
            side=side,
            shares=shares,
            price=price,
            gross_value=gross,
            commission=commission,
            tob_tax=tob_tax,
            slippage=slippage,
            net_value=net,
            broker_order_id=broker_order_id,
            order_type=order_type,
            executed_at=datetime.utcnow(),
        )
        self._s.add(trade)
        await self._s.flush()
        return trade

    async def get_recent_trades(self, days: int = 7) -> list[Trade]:
        cutoff = datetime.utcnow() - timedelta(days=days)
        result = await self._s.execute(
            select(Trade)
            .where(Trade.executed_at >= cutoff)
            .order_by(Trade.executed_at.desc())
            .limit(200)
        )
        return list(result.scalars().all())

    async def total_tob_paid(self, year: int | None = None) -> float:
        q = select(func.sum(Trade.tob_tax))
        if year:
            q = q.where(func.strftime("%Y", Trade.executed_at) == str(year))
        result = await self._s.execute(q)
        return float(result.scalar() or 0.0)

    async def total_commission_paid(self, days: int = 365) -> float:
        cutoff = datetime.utcnow() - timedelta(days=days)
        result = await self._s.execute(
            select(func.sum(Trade.commission)).where(Trade.executed_at >= cutoff)
        )
        return float(result.scalar() or 0.0)


class NAVRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def save_nav(
        self,
        nav: float,
        cash: float,
        equity: float,
        total_return: float,
        daily_return: float,
        drawdown: float,
        date: datetime | None = None,
    ) -> NAVSnapshot:
        snap = NAVSnapshot(
            date=date or datetime.utcnow(),
            nav=nav,
            cash=cash,
            equity=equity,
            total_return=total_return,
            daily_return=daily_return,
            drawdown=drawdown,
        )
        self._s.merge(snap)
        await self._s.flush()
        return snap

    async def get_history(self, days: int = 252) -> list[NAVSnapshot]:
        cutoff = datetime.utcnow() - timedelta(days=days)
        result = await self._s.execute(
            select(NAVSnapshot)
            .where(NAVSnapshot.date >= cutoff)
            .order_by(NAVSnapshot.date.asc())
        )
        return list(result.scalars().all())

    async def get_latest_nav(self) -> float | None:
        result = await self._s.execute(
            select(NAVSnapshot.nav).order_by(NAVSnapshot.date.desc()).limit(1)
        )
        return result.scalar()


class RebalanceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def log_rebalance(
        self,
        regime: str,
        optimizer: str,
        n_trades: int,
        total_turnover: float,
        total_tob: float,
        trigger: str,
    ) -> RebalanceLog:
        log = RebalanceLog(
            date=datetime.utcnow(),
            regime=regime,
            optimizer=optimizer,
            n_trades=n_trades,
            total_turnover=total_turnover,
            total_tob=total_tob,
            trigger=trigger,
        )
        self._s.add(log)
        await self._s.flush()
        return log

    async def rebalances_today(self) -> int:
        today = datetime.utcnow().date()
        result = await self._s.execute(
            select(func.count(RebalanceLog.id)).where(
                func.date(RebalanceLog.date) == str(today)
            )
        )
        return int(result.scalar() or 0)
