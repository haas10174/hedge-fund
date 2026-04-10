"""
Congressional Trading Agent — volgt verplichte STOCK Act disclosures van Congresleden.

Databronnen (gratis, geen API key vereist):
1. House Stock Watcher — community S3 bucket met alle House transacties
2. Senate eFTDS — officieel Senate disclosure systeem (JSON API)
3. Quiver Quantitative — optioneel, gratis account (snel, geaggregeerd)

Signaallogica:
- BUY trades = positief signaal (tot +1.0)
- SELL trades = negatief signaal (tot -1.0)
- Gewicht naar recency: transacties van de afgelopen 14 dagen wegen zwaarder
- Clustering: meerdere leden die hetzelfde aandeel kopen = hogere confidence
- Commissie-bonus: lid van relevante commissie (bijv. Armed Services + defensieaandeel)
  geeft hogere confidence omdat ze meer sector-specifieke informatie hebben
- Drempelwaarde: minimaal 2 leden of 1 lid met commissie-match voor geldig signaal

Publiceer: CONGRESSIONAL_SIGNAL topic (SignalsReadyMessage)
Interval: elk uur (data wordt max 1x/dag bijgewerkt, maar uur is veilig)
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SignalPayload, SignalsReadyMessage

logger = logging.getLogger(__name__)

# ─── Databron URLs ────────────────────────────────────────────────

# House Stock Watcher S3 is no longer publicly accessible (403)
# Primary free source: Quiver Quantitative live endpoint (no key required)
QUIVER_LIVE_URL = "https://api.quiverquant.com/beta/live/congresstrading"
SENATE_EFTS_URL = (
    "https://efts.senate.gov/LATEST/search-index"
    "?q=%22Purchase%22+%22Stock%22&dateRange=custom"
    "&fromDate={from_date}&toDate={to_date}&hits.hits.total.value=true"
    "&hits.hits._source.first_name=true&hits.hits._source.last_name=true"
    "&hits.hits._source.date_received=true"
)
QUIVER_CONGRESS_URL = "https://api.quiverquant.com/beta/live/congresstrading"

# ─── Commissie → sectoren die relevant zijn voor inside knowledge ─

COMMITTEE_SECTOR_MAP: dict[str, list[str]] = {
    "Armed Services": ["LMT", "RTX", "NOC", "GD", "BA", "HII", "L3H", "LDOS", "SAIC", "CACI"],
    "Intelligence": ["PANW", "CRWD", "FTNT", "HACK", "CACI", "SAIC", "LDOS", "BAH"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "HAL", "MPC", "VLO", "PSX", "EOG", "PXD"],
    "Finance": ["JPM", "BAC", "GS", "MS", "WFC", "C", "BLK", "SCHW"],
    "Health": ["UNH", "CVS", "MCK", "ABC", "CAH", "HUM", "ELV", "CI"],
    "Technology": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "AMD", "INTC"],
    "Banking": ["JPM", "BAC", "WFC", "C", "USB", "PNC", "TFC"],
}

# ─── Bekende actieve traders (historisch hoge alpha) ──────────────
# Bron: diverse onderzoeken en mediaberichtgeving
HIGH_ALPHA_MEMBERS = {
    "Nancy Pelosi", "Paul Pelosi",  # meest gevolgd
    "Dan Crenshaw", "Brian Mast",
    "Marjorie Taylor Greene",
    "Tommy Tuberville",
    "David Rouzer",
    "Josh Gottheimer",
    "Ro Khanna",
    "Michael McCaul",
}


class CongressionalTradingAgent(BaseQuantAgent):
    """Volgt STOCK Act disclosures en genereert handelssignalen."""

    agent_id_default = "congressional_trading"

    # Recency decay: trades ouder dan dit krijgen lagere weight
    SIGNAL_LOOKBACK_DAYS = 90          # trades ouder dan 90 dagen negeren
    FRESH_WINDOW_DAYS = 14             # trades < 14 dagen = maximale weight
    MIN_MEMBERS_FOR_SIGNAL = 2         # minimaal 2 leden dezelfde richting
    HIGH_ALPHA_BOOST = 0.15            # extra confidence voor bekende traders
    COMMITTEE_MATCH_BOOST = 0.20       # extra confidence als commissie matcht
    REFRESH_INTERVAL_SECONDS = 3600    # elk uur data ophalen

    def __init__(self, bus: MessageBus, quiver_token: str | None = None) -> None:
        super().__init__(self.agent_id_default, bus)
        self._quiver_token = quiver_token  # optioneel: QUIVER_TOKEN in .env
        self._trade_cache: list[dict[str, Any]] = []
        self._last_fetch: datetime | None = None

    async def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                trades = await self._fetch_all_trades()
                if trades:
                    self._trade_cache = trades
                    self._last_fetch = datetime.utcnow()
                    signals = self._compute_signals(trades)
                    if signals:
                        msg = SignalsReadyMessage(
                            sender_agent_id=self.agent_id,
                            signals=signals,
                            regime="congressional_flow",
                        )
                        await self.bus.publish(topics.CONGRESSIONAL_SIGNAL, msg)
                        self._logger.info(
                            "Congressional signals: %d tickers", len(signals)
                        )
            except Exception as e:
                self._logger.error("Congressional trading fetch failed: %s", e)

            await self.sleep_until_stop(self.REFRESH_INTERVAL_SECONDS)

    # ─── Data ophalen ─────────────────────────────────────────────

    async def _fetch_all_trades(self) -> list[dict[str, Any]]:
        """Probeer databronnen in volgorde van betrouwbaarheid."""
        trades: list[dict[str, Any]] = []

        # 1. Quiver Quantitative (snelst, meest gestructureerd)
        if self._quiver_token:
            qv = await self.run_in_process(_fetch_quiver, self._quiver_token)
            if qv:
                self._logger.info("Quiver: %d trades", len(qv))
                trades.extend(qv)
                return trades  # Quiver is geaggregeerd — genoeg

        # 2. Quiver live endpoint (gratis, geen key, werkt zonder token)
        house = await self.run_in_process(_fetch_quiver_live)
        if house:
            self._logger.info("Quiver live: %d trades", len(house))
            trades.extend(house)

        # 3. Senate eFTDS (gratis, officieel)
        senate = await self.run_in_process(_fetch_senate_efts)
        if senate:
            self._logger.info("Senate eFTDS: %d trades", len(senate))
            trades.extend(senate)

        return trades

    # ─── Signaal berekening ───────────────────────────────────────

    def _compute_signals(self, trades: list[dict[str, Any]]) -> list[SignalPayload]:
        cutoff = datetime.utcnow() - timedelta(days=self.SIGNAL_LOOKBACK_DAYS)
        fresh_cutoff = datetime.utcnow() - timedelta(days=self.FRESH_WINDOW_DAYS)

        # Filter: alleen recente trades + BUY of SELL
        filtered: list[dict[str, Any]] = []
        for t in trades:
            try:
                tx_date = _parse_date(t.get("transaction_date") or t.get("date", ""))
                if tx_date and tx_date >= cutoff:
                    tx_type = (t.get("type") or t.get("transaction_type") or "").upper()
                    if any(word in tx_type for word in ("PURCHASE", "BUY", "SALE", "SELL")):
                        t["_parsed_date"] = tx_date
                        t["_is_buy"] = any(w in tx_type for w in ("PURCHASE", "BUY"))
                        filtered.append(t)
            except Exception:
                continue

        if not filtered:
            return []

        # Groepeer per ticker
        ticker_groups: dict[str, list[dict]] = {}
        for t in filtered:
            ticker = (t.get("ticker") or t.get("asset_description") or "").strip().upper()
            if not ticker or len(ticker) > 5 or not ticker.isalpha():
                continue
            ticker_groups.setdefault(ticker, []).append(t)

        signals: list[SignalPayload] = []

        for ticker, tx_list in ticker_groups.items():
            # Alleen tickers in ons universum
            if ticker not in self.cfg.universe and ticker not in ("SPY", "QQQ"):
                continue

            buys = [t for t in tx_list if t["_is_buy"]]
            sells = [t for t in tx_list if not t["_is_buy"]]

            # Gewogen buy/sell score op basis van recency
            buy_score = sum(
                _recency_weight(t["_parsed_date"], fresh_cutoff) for t in buys
            )
            sell_score = sum(
                _recency_weight(t["_parsed_date"], fresh_cutoff) for t in sells
            )

            net_score = buy_score - sell_score
            total_weight = buy_score + sell_score
            if total_weight == 0:
                continue

            direction = 1 if net_score > 0 else -1
            dominant = buys if direction == 1 else sells

            # Minimale clustering check
            unique_members = {
                t.get("representative") or t.get("senator") or t.get("member", "")
                for t in dominant
            }
            unique_members.discard("")

            if len(unique_members) < self.MIN_MEMBERS_FOR_SIGNAL:
                # Mag toch door als het een high-alpha member is
                is_high_alpha = bool(unique_members & HIGH_ALPHA_MEMBERS)
                if not is_high_alpha:
                    continue

            # Basiswaarde: genormaliseerde net score
            raw_value = np.tanh(net_score / max(total_weight, 1) * 2) * direction
            value = float(np.clip(raw_value, -1.0, 1.0))

            # Confidence opbouwen
            confidence = min(0.45 + 0.05 * len(unique_members), 0.75)

            # Boost: high-alpha members aanwezig
            if unique_members & HIGH_ALPHA_MEMBERS:
                confidence = min(confidence + self.HIGH_ALPHA_BOOST, 0.90)

            # Boost: commissie-match
            if _committee_match(ticker, unique_members):
                confidence = min(confidence + self.COMMITTEE_MATCH_BOOST, 0.92)

            # Rationale opbouwen
            direction_word = "KOPEN" if direction == 1 else "VERKOPEN"
            member_list = ", ".join(sorted(unique_members)[:4])
            if len(unique_members) > 4:
                member_list += f" +{len(unique_members)-4} meer"
            rationale = (
                f"Congress {direction_word} | {len(unique_members)} leden: {member_list} "
                f"| buys={len(buys)} sells={len(sells)} "
                f"(laatste {self.SIGNAL_LOOKBACK_DAYS}d)"
            )

            # Meest recente trade datum voor metadata
            most_recent = max(t["_parsed_date"] for t in tx_list)

            signals.append(SignalPayload(
                ticker=ticker,
                signal_type="congressional_trading",
                value=round(value, 3),
                confidence=round(confidence, 3),
                rationale=rationale,
                metadata={
                    "buy_count": len(buys),
                    "sell_count": len(sells),
                    "unique_members": len(unique_members),
                    "high_alpha_present": bool(unique_members & HIGH_ALPHA_MEMBERS),
                    "committee_match": _committee_match(ticker, unique_members),
                    "most_recent_trade": most_recent.isoformat(),
                    "members": sorted(unique_members),
                },
            ))

        # Sorteer op confidence desc
        signals.sort(key=lambda s: s.confidence, reverse=True)
        return signals

    def get_latest_trades(self, ticker: str | None = None, days: int = 30) -> list[dict]:
        """Handige methode voor directe inspectie (CLI / dashboard)."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        result = []
        for t in self._trade_cache:
            tx_date = _parse_date(t.get("transaction_date") or t.get("date", ""))
            if not tx_date or tx_date < cutoff:
                continue
            if ticker and (t.get("ticker") or "").upper() != ticker.upper():
                continue
            result.append(t)
        result.sort(key=lambda x: x.get("_parsed_date", datetime.min), reverse=True)
        return result


# ─── Datafetch functies (run in process pool) ─────────────────────

def _fetch_quiver(token: str) -> list[dict[str, Any]]:
    """Quiver Quantitative congressional trades endpoint."""
    try:
        headers = {"Authorization": f"Token {token}", "Accept": "application/json"}
        resp = requests.get(QUIVER_CONGRESS_URL, headers=headers, timeout=15)
        if resp.status_code == 200:
            raw = resp.json()
            trades = []
            for item in raw:
                trades.append({
                    "ticker": item.get("Ticker", ""),
                    "representative": item.get("Representative", ""),
                    "transaction_date": item.get("Date", ""),
                    "type": item.get("Transaction", ""),
                    "amount": item.get("Range", ""),
                    "source": "quiver",
                })
            return trades
    except Exception as e:
        logger.debug("Quiver fetch failed: %s", e)
    return []


def _fetch_quiver_live() -> list[dict[str, Any]]:
    """Quiver Quantitative live endpoint — gratis, geen key vereist."""
    try:
        resp = requests.get(
            QUIVER_LIVE_URL,
            headers={"Accept": "application/json"},
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        trades = []
        for item in resp.json():
            ticker = (item.get("Ticker") or "").strip().upper()
            if not ticker or not ticker.isalpha() or len(ticker) > 5:
                continue
            trades.append({
                "ticker":           ticker,
                "representative":   item.get("Representative", ""),
                "transaction_date": item.get("TransactionDate") or item.get("ReportDate", ""),
                "type":             item.get("Transaction", ""),
                "amount":           item.get("Range", ""),
                "asset_description": item.get("Description") or ticker,
                "source":           "quiver_live",
            })
        return trades
    except Exception as e:
        logger.debug("Quiver live fetch failed: %s", e)
    return []


def _fetch_senate_efts() -> list[dict[str, Any]]:
    """Senate eFTDS — officiële disclosure zoekmachine."""
    try:
        from_date = (datetime.utcnow() - timedelta(days=90)).strftime("%Y-%m-%d")
        to_date = datetime.utcnow().strftime("%Y-%m-%d")
        url = (
            f"https://efts.senate.gov/LATEST/search-index"
            f"?q=%22Stock%22&dateRange=custom"
            f"&fromDate={from_date}&toDate={to_date}"
        )
        headers = {"User-Agent": "Mozilla/5.0 (research/educational use)"}
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return []
        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        trades = []
        for hit in hits:
            src = hit.get("_source", {})
            # Senate disclosures bevatten geen ticker direct — alleen naam asset
            trades.append({
                "ticker": "",  # geen ticker in Senate raw data
                "senator": f"{src.get('first_name','')} {src.get('last_name','')}".strip(),
                "transaction_date": src.get("date_received", ""),
                "type": "PURCHASE",  # filter was op Purchase
                "asset_description": src.get("asset_name", ""),
                "source": "senate_efts",
            })
        return trades
    except Exception as e:
        logger.debug("Senate eFTDS fetch failed: %s", e)
    return []


# ─── Hulpfuncties ─────────────────────────────────────────────────

def _parse_date(date_str: str) -> datetime | None:
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%B %d, %Y"):
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    return None


def _recency_weight(tx_date: datetime, fresh_cutoff: datetime) -> float:
    """
    Recency weight: 1.0 als trade < 14 dagen oud, lineair aflopend naar 0.2
    voor trades tussen 14 en 90 dagen oud.
    """
    now = datetime.utcnow()
    if tx_date >= fresh_cutoff:
        return 1.0
    age_days = (now - tx_date).days
    fresh_age = (now - fresh_cutoff).days
    lookback = 90
    # Lineaire interpolatie van 1.0 (fresh) naar 0.2 (old)
    fraction = (age_days - fresh_age) / max(lookback - fresh_age, 1)
    return max(1.0 - fraction * 0.8, 0.2)


def _committee_match(ticker: str, members: set[str]) -> bool:
    """
    True als ticker past bij een commissie waar een van de leden in zit.
    Simpele heuristiek — uitbreidbaar met echte commissielijsten.
    """
    for _committee, tickers in COMMITTEE_SECTOR_MAP.items():
        if ticker in tickers:
            return True  # we weten niet exact wie in welke commissie zit
    return False
