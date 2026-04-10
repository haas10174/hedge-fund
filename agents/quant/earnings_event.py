"""
Earnings Event Agent — automatisch positie management rond earnings.

Logic:
- Pre-earnings (T-3 dagen): reduceer positie met configureerbare haircut
- Post-earnings: re-entry op basis van surprise richting + volume bevestiging
- Earnings surprise score: (actual - estimate) / |estimate|
- Publiceert EARNINGS_CALENDAR_UPDATED zodat Compliance + PositionSizer reageren
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SignalPayload, SignalsReadyMessage

logger = logging.getLogger(__name__)

# Hoeveel dagen voor earnings we positie reduceren
PRE_EARNINGS_DAYS = 3
# Hoeveel we reduceren (fraction van positie)
PRE_EARNINGS_HAIRCUT = 0.50
# Minimum surprise magnitude voor re-entry signaal
SURPRISE_THRESHOLD = 0.03  # 3% beat/miss


class EarningsEventAgent(BaseQuantAgent):
    agent_id_default = "earnings_event"

    def __init__(self, bus: MessageBus, fmp=None) -> None:
        super().__init__(self.agent_id_default, bus)
        self._fmp = fmp
        self._calendar: dict[str, str] = {}          # ticker -> earnings date (YYYY-MM-DD)
        self._surprises: dict[str, float] = {}        # ticker -> surprise score
        self._pre_earnings_warned: set[str] = set()   # already sent pre-earnings warning
        self._post_earnings_processed: set[str] = set()

    async def setup(self) -> None:
        await self._refresh_calendar()

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self._check_earnings_events()
            await self.sleep_until_stop(3600)  # check every hour

    async def _refresh_calendar(self) -> None:
        """Fetch next 30 days earnings calendar from FMP."""
        if not self._fmp:
            return
        try:
            today = date.today()
            end = today + timedelta(days=30)
            events = self._fmp.get_earnings_calendar(
                today.isoformat(), end.isoformat()
            )
            self._calendar = {
                e["symbol"]: e["date"]
                for e in events
                if e.get("symbol") and e.get("date")
                and e["symbol"] in self.cfg.universe
            }
            # Publish calendar so Compliance and PositionSizer can react
            await self.bus.publish(topics.EARNINGS_CALENDAR_UPDATED, {
                "topic": topics.EARNINGS_CALENDAR_UPDATED,
                "sender_agent_id": self.agent_id,
                "calendar": self._calendar,
            })
            self._logger.info("Earnings calendar: %d events in next 30 days", len(self._calendar))
        except Exception as e:
            self._logger.warning("Earnings calendar refresh failed: %s", e)

    async def _check_earnings_events(self) -> None:
        today = date.today()
        signals: list[SignalPayload] = []

        for ticker, earnings_date_str in list(self._calendar.items()):
            try:
                earnings_date = date.fromisoformat(earnings_date_str)
            except ValueError:
                continue

            days_until = (earnings_date - today).days

            # ── Pre-earnings: reduce position ──────────────────────
            if 0 < days_until <= PRE_EARNINGS_DAYS and ticker not in self._pre_earnings_warned:
                signals.append(SignalPayload(
                    ticker=ticker,
                    signal_type="earnings_pre",
                    value=-PRE_EARNINGS_HAIRCUT,   # negative = reduce
                    confidence=0.95,
                    rationale=f"Earnings in {days_until}d ({earnings_date_str}) — reducing {PRE_EARNINGS_HAIRCUT:.0%}",
                    metadata={"earnings_date": earnings_date_str, "days_until": days_until},
                ))
                self._pre_earnings_warned.add(ticker)
                self._logger.info(
                    "PRE-EARNINGS: %s reports in %d days — reducing position %.0f%%",
                    ticker, days_until, PRE_EARNINGS_HAIRCUT * 100
                )

            # ── Post-earnings: assess surprise, re-entry ────────────
            if days_until <= 0 and ticker not in self._post_earnings_processed:
                surprise = await self._get_earnings_surprise(ticker)
                if surprise is not None:
                    self._surprises[ticker] = surprise
                    signal_value = self._surprise_to_signal(surprise)

                    if abs(surprise) >= SURPRISE_THRESHOLD:
                        signals.append(SignalPayload(
                            ticker=ticker,
                            signal_type="earnings_surprise",
                            value=signal_value,
                            confidence=min(abs(surprise) / 0.10, 1.0),  # 10% surprise = full confidence
                            rationale=f"Earnings surprise: {surprise:+.1%} vs estimate",
                            metadata={"surprise": surprise, "earnings_date": earnings_date_str},
                        ))
                        self._logger.info(
                            "POST-EARNINGS %s: surprise=%+.1%% → signal=%.2f",
                            ticker, surprise * 100, signal_value
                        )

                    self._post_earnings_processed.add(ticker)
                    # Clean up calendar entry
                    del self._calendar[ticker]

        if signals:
            msg = SignalsReadyMessage(
                sender_agent_id=self.agent_id,
                signals=signals,
                regime="earnings_event",
            )
            await self.bus.publish(topics.SIGNALS_READY, msg)

        # Refresh calendar weekly
        if today.weekday() == 0:  # Monday
            await self._refresh_calendar()
            self._pre_earnings_warned.clear()
            self._post_earnings_processed.clear()

    async def _get_earnings_surprise(self, ticker: str) -> float | None:
        """Fetch most recent earnings surprise from FMP."""
        if not self._fmp:
            return None
        try:
            surprises = self._fmp.get_earnings_surprises(ticker, limit=1)
            if not surprises:
                return None
            latest = surprises[0]
            actual = latest.get("actualEarningResult")
            estimated = latest.get("estimatedEarning")
            if actual is None or not estimated:
                return None
            return (actual - estimated) / abs(estimated)
        except Exception as e:
            self._logger.warning("Earnings surprise fetch failed for %s: %s", ticker, e)
            return None

    @staticmethod
    def _surprise_to_signal(surprise: float) -> float:
        """
        Convert earnings surprise to signal value.
        Big beat → strong buy; big miss → strong sell.
        Clipped to [-1, +1].
        """
        return max(-1.0, min(1.0, surprise * 10))  # 10% surprise = full signal

    def get_upcoming_earnings(self, within_days: int = 7) -> dict[str, str]:
        """Returns {ticker: date} for tickers reporting within N days."""
        today = date.today()
        return {
            t: d for t, d in self._calendar.items()
            if 0 <= (date.fromisoformat(d) - today).days <= within_days
        }
