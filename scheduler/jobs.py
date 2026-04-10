"""
APScheduler job definitions — marktkalender-gebaseerde scheduling.
Gebruikt asyncio scheduler zodat jobs direct met de agents integreren.

Market schedule (US Eastern):
  Pre-market:   08:30 ET — CIO directive, macro update
  Market open:  09:30 ET — regime check, factor scan
  Mid-day:      12:00 ET — alpha refresh, risk snapshot
  Post-close:   16:30 ET — attribution, rebalance beslissing
  EOD:          17:00 ET — NAV snapshot, database cleanup
"""
from __future__ import annotations

import logging
from datetime import datetime

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger("hedge_fund.scheduler")


def build_scheduler(bus) -> AsyncIOScheduler:
    """Bouw de APScheduler met alle hedge fund jobs. Geef de MessageBus mee."""
    scheduler = AsyncIOScheduler(timezone="America/New_York")

    # ── Pre-market 08:30 ET — CIO start-of-day directive ─────────
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon-fri", hour=8, minute=30))
    async def pre_market():
        from messaging import topics
        logger.info("SCHEDULER: pre-market trigger")
        await bus.publish(topics.SCHEDULER_TRIGGER, {
            "sender_agent_id": "scheduler",
            "event": "pre_market",
            "timestamp": datetime.utcnow().isoformat(),
        })

    # ── Market open 09:30 ET — regime detectie + factor scan ─────
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon-fri", hour=9, minute=30))
    async def market_open():
        from messaging import topics
        logger.info("SCHEDULER: market open trigger")
        await bus.publish(topics.SCHEDULER_TRIGGER, {
            "sender_agent_id": "scheduler",
            "event": "market_open",
            "timestamp": datetime.utcnow().isoformat(),
        })

    # ── Mid-day 12:00 ET — alpha refresh ─────────────────────────
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon-fri", hour=12, minute=0))
    async def mid_day():
        from messaging import topics
        logger.info("SCHEDULER: mid-day trigger")
        await bus.publish(topics.SCHEDULER_TRIGGER, {
            "sender_agent_id": "scheduler",
            "event": "mid_day",
            "timestamp": datetime.utcnow().isoformat(),
        })

    # ── Post-close 16:30 ET — rebalance beslissing + attribution ─
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon-fri", hour=16, minute=30))
    async def post_close():
        from messaging import topics
        logger.info("SCHEDULER: post-close trigger")
        await bus.publish(topics.SCHEDULER_TRIGGER, {
            "sender_agent_id": "scheduler",
            "event": "post_close",
            "timestamp": datetime.utcnow().isoformat(),
        })

    # ── EOD 17:00 ET — NAV snapshot opslaan ──────────────────────
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon-fri", hour=17, minute=0))
    async def eod_snapshot():
        from messaging import topics
        logger.info("SCHEDULER: EOD snapshot trigger")
        await bus.publish(topics.SCHEDULER_TRIGGER, {
            "sender_agent_id": "scheduler",
            "event": "eod_snapshot",
            "timestamp": datetime.utcnow().isoformat(),
        })

    # ── Weekend zaterdag 10:00 — walk-forward re-optimalisatie ───
    @scheduler.scheduled_job(CronTrigger(day_of_week="sat", hour=10, minute=0))
    async def weekly_optimization():
        from messaging import topics
        logger.info("SCHEDULER: weekly optimization trigger")
        await bus.publish(topics.SCHEDULER_TRIGGER, {
            "sender_agent_id": "scheduler",
            "event": "weekly_optimization",
            "timestamp": datetime.utcnow().isoformat(),
        })

    logger.info("Scheduler gebouwd: 6 jobs geregistreerd (ma-vr marktkalender)")
    return scheduler
