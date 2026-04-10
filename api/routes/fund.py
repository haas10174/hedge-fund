"""
REST API routes voor het hedge fund systeem.
Endpoints: NAV, posities, signalen, agent status, handmatige triggers.

Start apart via: uvicorn api.app:app --port 8000
Of geintegreerd via main.py (asyncio task).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/v1", tags=["fund"])


# ── NAV & Performance ─────────────────────────────────────────────

@router.get("/nav")
async def get_nav_history(
    days: int = Query(default=30, ge=1, le=365),
) -> dict[str, Any]:
    """Haal NAV history op voor de laatste N dagen."""
    from db.session import get_session
    from db.repositories.trades import NAVRepository
    async with get_session() as session:
        repo = NAVRepository(session)
        since = datetime.utcnow() - timedelta(days=days)
        rows = await repo.get_since(since)
        return {
            "nav_history": [
                {"date": r.timestamp.date().isoformat(), "nav": r.nav, "drawdown": r.drawdown_pct}
                for r in rows
            ],
            "count": len(rows),
        }


@router.get("/nav/latest")
async def get_latest_nav() -> dict[str, Any]:
    """Haal de meest recente NAV op."""
    from db.session import get_session
    from db.repositories.trades import NAVRepository
    async with get_session() as session:
        repo = NAVRepository(session)
        row = await repo.get_latest()
        if not row:
            return {"nav": 100_000.0, "drawdown": 0.0, "note": "no data yet"}
        return {
            "nav": row.nav,
            "drawdown_pct": row.drawdown_pct,
            "timestamp": row.timestamp.isoformat(),
        }


# ── Posities ──────────────────────────────────────────────────────

@router.get("/positions")
async def get_positions() -> dict[str, Any]:
    """Haal huidige portfolio posities op."""
    from db.session import get_session
    from db.repositories.trades import TradeRepository
    async with get_session() as session:
        repo = TradeRepository(session)
        positions = await repo.get_open_positions()
        return {
            "positions": [
                {
                    "ticker": p.ticker,
                    "quantity": p.quantity,
                    "avg_cost": p.avg_cost,
                    "market_value": p.market_value,
                    "unrealized_pnl": p.unrealized_pnl,
                    "weight": p.weight_pct,
                }
                for p in positions
            ],
            "count": len(positions),
        }


# ── Trades ────────────────────────────────────────────────────────

@router.get("/trades")
async def get_recent_trades(
    days: int = Query(default=7, ge=1, le=90),
) -> dict[str, Any]:
    """Haal recente trades op inclusief TOB kosten."""
    from db.session import get_session
    from db.repositories.trades import TradeRepository
    async with get_session() as session:
        repo = TradeRepository(session)
        since = datetime.utcnow() - timedelta(days=days)
        trades = await repo.get_since(since)
        total_tob = sum(t.tob_cost for t in trades if t.tob_cost)
        return {
            "trades": [
                {
                    "ticker": t.ticker,
                    "side": t.side,
                    "quantity": t.quantity,
                    "price": t.fill_price,
                    "tob_cost": t.tob_cost,
                    "timestamp": t.timestamp.isoformat(),
                }
                for t in trades
            ],
            "count": len(trades),
            "total_tob_cost": total_tob,
        }


# ── Signalen ──────────────────────────────────────────────────────

@router.get("/signals")
async def get_latest_signals(
    ticker: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Haal de meest recente alpha signalen op."""
    from db.session import get_session
    from db.repositories.signals import SignalRepository
    async with get_session() as session:
        repo = SignalRepository(session)
        if ticker:
            signals = await repo.get_latest(ticker, limit=limit)
        else:
            signals = await repo.get_all_latest(limit=limit)
        return {
            "signals": [
                {
                    "ticker": s.ticker,
                    "signal_type": s.signal_type,
                    "value": s.value,
                    "confidence": s.confidence,
                    "agent_id": s.agent_id,
                    "timestamp": s.timestamp.isoformat(),
                }
                for s in signals
            ],
            "count": len(signals),
        }


# ── Agent Status ──────────────────────────────────────────────────

@router.get("/agents")
async def get_agent_status() -> dict[str, Any]:
    """Haal live status van alle agents op."""
    from utils.agent_registry import get_all
    return {"agents": get_all()}


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: str) -> dict[str, Any]:
    """Haal status van een specifieke agent op."""
    from utils.agent_registry import get_agent
    data = get_agent(agent_id)
    if data.get("status") == "offline" and "updated_at" not in data:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' niet gevonden")
    return data


# ── Rebalance Log ─────────────────────────────────────────────────

@router.get("/rebalances")
async def get_rebalance_log(
    days: int = Query(default=30, ge=1, le=365),
) -> dict[str, Any]:
    """Haal rebalance history op met TOB kosten."""
    from db.session import get_session
    from db.repositories.trades import RebalanceRepository
    async with get_session() as session:
        repo = RebalanceRepository(session)
        since = datetime.utcnow() - timedelta(days=days)
        rows = await repo.get_since(since)
        return {
            "rebalances": [
                {
                    "trigger": r.trigger,
                    "turnover": r.turnover,
                    "estimated_tob": r.estimated_tob,
                    "net_expected_value": r.net_expected_value,
                    "executed": r.executed,
                    "timestamp": r.timestamp.isoformat(),
                }
                for r in rows
            ],
            "count": len(rows),
        }


# ── LLM Cost Tracking ─────────────────────────────────────────────

@router.get("/costs/llm")
async def get_llm_costs(
    days: int = Query(default=7, ge=1, le=90),
) -> dict[str, Any]:
    """Haal LLM API kosten per agent op."""
    from db.session import get_session
    from db.repositories.agent_logs import AgentLogRepository
    async with get_session() as session:
        repo = AgentLogRepository(session)
        costs = await repo.daily_llm_cost(days=days)
        return {"daily_costs": costs, "days": days}


# ── Handmatige Triggers (alleen paper trading) ────────────────────

@router.post("/trigger/rebalance")
async def trigger_rebalance() -> dict[str, str]:
    """Forceer een rebalance check (alleen paper trading)."""
    from config.settings import settings
    if not settings.paper_trading:
        raise HTTPException(status_code=403, detail="Handmatige trigger alleen in paper trading modus")
    # Bus is niet beschikbaar via REST — schrijf naar een trigger file
    import json
    from pathlib import Path
    trigger_path = Path("manual_triggers.json")
    triggers = json.loads(trigger_path.read_text()) if trigger_path.exists() else []
    triggers.append({"type": "rebalance", "timestamp": datetime.utcnow().isoformat()})
    trigger_path.write_text(json.dumps(triggers, indent=2))
    return {"status": "queued", "message": "Rebalance trigger in wachtrij geplaatst"}


@router.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat(), "service": "AlphaEngine Fund API"}
