"""Execution Agent — VWAP/TWAP order slicing, market impact, Alpaca submission."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import OrderFilledMessage, OrderSubmittedMessage, ProposedOrder


class ExecutionAgent(BaseQuantAgent):
    agent_id_default = "execution"

    def __init__(self, bus: MessageBus, broker: Any) -> None:
        super().__init__(self.agent_id_default, bus)
        self._broker = broker
        self._pending_orders: list[ProposedOrder] = []
        self._adv: dict[str, float] = {}  # average daily volume
        self._nav: float = 100_000.0

        # Positie tracking voor profit ladder en alpha trailing stop
        self._open_positions: dict[str, dict] = {}  # ticker -> {qty, entry_price, ladder_taken}

        bus.subscribe(topics.COMPLIANCE_REVIEWED,    self._on_compliance)
        bus.subscribe(topics.RISK_BREACH,            self._on_risk_breach)
        bus.subscribe(topics.ALPHA_TRAIL_STOP,       self._on_alpha_trail_stop)
        bus.subscribe(topics.ORDER_FILLED,           self._on_fill)

    async def _on_compliance(self, msg: dict) -> None:
        orders = msg.get("approved_orders", [])
        if not orders:
            return

        # Haal live posities op van Alpaca — handel alleen de delta
        try:
            live = await self._broker.get_positions()
            held = {p["ticker"]: p["qty"] for p in live}
            account = await self._broker.get_account()
            nav = float(account.get("portfolio_value") or self._nav)
        except Exception:
            held = {}
            nav = self._nav

        for order in orders:
            o = ProposedOrder(**order)
            try:
                price = await self._get_last_price(o.ticker)
                if not price:
                    continue
                target_shares = int(abs(o.quantity) * nav / price)
                current_shares = int(held.get(o.ticker, 0))
                delta = target_shares - current_shares
                if abs(delta) < 1:
                    continue  # al op target

                side = "buy" if delta > 0 else "sell"
                self._logger.info("DELTA %s %s: target=%d huidig=%d delta=%+d",
                                  side.upper(), o.ticker, target_shares, current_shares, delta)
                try:
                    broker_id = await self._broker.submit_order(
                        ticker=o.ticker, side=side,
                        qty=abs(delta), order_type="market",
                    )
                    await self.bus.publish(topics.ORDER_SUBMITTED, {
                        "sender_agent_id": self.agent_id,
                        "ticker": o.ticker, "side": side,
                        "quantity": abs(delta), "broker_id": broker_id,
                    })
                except Exception as e:
                    self._logger.error("Delta order mislukt %s: %s", o.ticker, e)
            except Exception as e:
                self._logger.debug("Delta berekening %s: %s", o.ticker, e)

    async def _on_risk_breach(self, msg: dict) -> None:
        if msg.get("severity") == "emergency":
            self._logger.warning("EMERGENCY: liquidating all positions")
            await self._emergency_liquidate()

    async def _on_alpha_trail_stop(self, msg: dict) -> None:
        """Alpha trailing stop: exit posities waarvan alpha gedegradeerd is."""
        tickers = msg.get("tickers", [])
        for ticker in tickers:
            pos = self._open_positions.get(ticker)
            if pos and pos.get("qty", 0) > 0:
                self._logger.warning("ALPHA TRAIL EXIT: %s qty=%d", ticker, pos["qty"])
                try:
                    await self._broker.submit_order(
                        ticker=ticker, side="sell",
                        qty=pos["qty"], order_type="market",
                    )
                    await self.bus.publish(topics.ORDER_SUBMITTED, {
                        "sender_agent_id": self.agent_id,
                        "ticker": ticker, "side": "sell",
                        "quantity": pos["qty"], "reason": "alpha_trail_stop",
                    })
                except Exception as e:
                    self._logger.error("Alpha trail exit failed %s: %s", ticker, e)

    async def _on_fill(self, msg: dict) -> None:
        """Track posities voor profit ladder."""
        ticker = msg.get("ticker", "")
        side   = msg.get("side", "")
        qty    = float(msg.get("quantity", 0))
        price  = float(msg.get("fill_price", 0))
        if side == "buy" and ticker and price > 0:
            self._open_positions[ticker] = {
                "qty": qty, "entry_price": price,
                "ladder_taken": [],   # welke niveaus al genomen: [1, 2]
            }
        elif side == "sell" and ticker in self._open_positions:
            pos = self._open_positions[ticker]
            pos["qty"] = max(0, pos["qty"] - qty)
            if pos["qty"] <= 0:
                del self._open_positions[ticker]

    async def run(self) -> None:
        while not self._stop_event.is_set():
            # Drain all pending orders each cycle
            while self._pending_orders:
                order = self._pending_orders.pop(0)
                await self._execute_order(order)
            await self._check_profit_ladder()
            await self.sleep_until_stop(60)  # elke minuut profit check

    async def _check_profit_ladder(self) -> None:
        """
        Profit ladder: vergrendel winst op 3 niveaus.
          Niveau 1: +4%  → verkoop 33% van positie
          Niveau 2: +8%  → verkoop nog eens 33%
          Niveau 3: +15% → verkoop resterende 50% (trailing)
        """
        if not self._open_positions:
            return
        for ticker, pos in list(self._open_positions.items()):
            entry = pos.get("entry_price", 0)
            qty   = pos.get("qty", 0)
            taken = pos.get("ladder_taken", [])
            if entry <= 0 or qty <= 0:
                continue
            try:
                current = await self._get_last_price(ticker)
                if not current:
                    continue
                ret = (current - entry) / entry

                # Niveau 1: +4% → sell 33%
                if ret >= 0.04 and 1 not in taken:
                    sell_qty = max(1, int(qty * 0.33))
                    await self._broker.submit_order(ticker=ticker, side="sell",
                                                    qty=sell_qty, order_type="market")
                    pos["ladder_taken"].append(1)
                    pos["qty"] -= sell_qty
                    self._logger.info("PROFIT LADDER L1 +4%%: %s sell %d (return=%.1f%%)",
                                      ticker, sell_qty, ret * 100)
                    await self.bus.publish(topics.PROFIT_TARGET_HIT, {
                        "sender_agent_id": self.agent_id,
                        "ticker": ticker, "level": 1,
                        "return_pct": ret, "qty_sold": sell_qty,
                    })

                # Niveau 2: +8% → sell nog 33%
                elif ret >= 0.08 and 2 not in taken:
                    sell_qty = max(1, int(qty * 0.33))
                    await self._broker.submit_order(ticker=ticker, side="sell",
                                                    qty=sell_qty, order_type="market")
                    pos["ladder_taken"].append(2)
                    pos["qty"] -= sell_qty
                    self._logger.info("PROFIT LADDER L2 +8%%: %s sell %d (return=%.1f%%)",
                                      ticker, sell_qty, ret * 100)
                    await self.bus.publish(topics.PROFIT_TARGET_HIT, {
                        "sender_agent_id": self.agent_id,
                        "ticker": ticker, "level": 2,
                        "return_pct": ret, "qty_sold": sell_qty,
                    })

                # Niveau 3: +15% → sell rest (lock in)
                elif ret >= 0.15 and 3 not in taken:
                    sell_qty = pos["qty"]
                    await self._broker.submit_order(ticker=ticker, side="sell",
                                                    qty=sell_qty, order_type="market")
                    pos["ladder_taken"].append(3)
                    pos["qty"] = 0
                    self._logger.info("PROFIT LADDER L3 +15%%: %s FULL EXIT (return=%.1f%%)",
                                      ticker, ret * 100)
                    await self.bus.publish(topics.PROFIT_TARGET_HIT, {
                        "sender_agent_id": self.agent_id,
                        "ticker": ticker, "level": 3,
                        "return_pct": ret, "qty_sold": sell_qty,
                    })

            except Exception as e:
                self._logger.debug("Profit ladder check %s: %s", ticker, e)

    def set_nav(self, nav: float) -> None:
        self._nav = nav

    def update_adv(self, adv: dict[str, float]) -> None:
        self._adv.update(adv)

    async def _execute_order(self, order: ProposedOrder) -> None:
        # Haal live NAV op van broker zodat we niet over budget gaan
        try:
            account = await self._broker.get_account()
            self._nav = float(account.get("portfolio_value") or account.get("equity") or self._nav)
        except Exception:
            pass
        nav = self._nav
        target_usd = abs(order.quantity) * nav
        price = await self._get_last_price(order.ticker)
        if not price or price <= 0:
            self._logger.warning("No price for %s, skipping", order.ticker)
            return

        shares = int(target_usd / price)
        if shares == 0:
            return

        # Market impact estimate
        adv = self._adv.get(order.ticker, 1_000_000)
        impact = self._estimate_impact(shares * price, adv, price)

        # Include Belgian TOB tax
        tob_cost = shares * price * self.cfg.tob_rate

        self._logger.info(
            "ORDER %s %s x%d @ ~$%.2f | impact=%.3f%% | TOB=$%.2f",
            order.side.upper(), order.ticker, shares, price, impact * 100, tob_cost,
        )

        if order.urgency == "emergency":
            order_type = "market"
        elif order.order_type == "vwap":
            await self._vwap_execute(order.ticker, order.side, shares, price)
            return
        else:
            order_type = "limit"

        try:
            broker_id = await self._broker.submit_order(
                ticker=order.ticker,
                side=order.side,
                qty=shares,
                order_type=order_type,
                limit_price=price * (0.999 if order.side == "buy" else 1.001) if order_type == "limit" else None,
            )

            submitted = OrderSubmittedMessage(
                sender_agent_id=self.agent_id,
                broker_order_id=broker_id,
                ticker=order.ticker,
                side=order.side,
                quantity=float(shares),
                order_type=order_type,
            )
            await self.bus.publish(topics.ORDER_SUBMITTED, submitted)

        except Exception as e:
            self._logger.error("Order submission failed for %s: %s", order.ticker, e)

    async def _vwap_execute(
        self, ticker: str, side: str, total_shares: int, ref_price: float
    ) -> None:
        """Slice into 12 equal chunks over 1 hour (5-min intervals)."""
        chunk = max(1, total_shares // 12)
        for i in range(12):
            if self._stop_event.is_set():
                break
            try:
                await self._broker.submit_order(
                    ticker=ticker, side=side, qty=chunk, order_type="market"
                )
                self._logger.debug("VWAP slice %d/12: %s x%d", i + 1, ticker, chunk)
            except Exception as e:
                self._logger.warning("VWAP slice failed: %s", e)
            await asyncio.sleep(300)  # 5 minutes

    async def _emergency_liquidate(self) -> None:
        positions = await self._broker.get_positions()
        for pos in positions:
            try:
                await self._broker.submit_order(
                    ticker=pos["ticker"],
                    side="sell",
                    qty=pos["qty"],
                    order_type="market",
                )
            except Exception as e:
                self._logger.error("Emergency liquidation failed for %s: %s", pos["ticker"], e)

    async def _get_last_price(self, ticker: str) -> float | None:
        try:
            bars = await self._broker.get_latest_bar(ticker)
            return bars.get("close") if bars else None
        except Exception:
            return None

    @staticmethod
    def _estimate_impact(order_usd: float, adv_usd: float, price: float) -> float:
        """Square-root market impact: eta * sigma * sqrt(Q/ADV)."""
        eta = 0.1
        sigma = 0.02  # assume 2% daily vol
        participation = order_usd / (adv_usd + 1e-10)
        return eta * sigma * np.sqrt(participation)
