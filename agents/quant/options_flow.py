"""
Options Flow Agent — unusual options activity als alpha signal.

Detecteert smart money via:
- Put/Call ratio (ticker-niveau + markt-niveau)
- Unusual options volume vs. open interest
- Large block trades (sweeps) — institutioneel gedrag
- Implied volatility skew — bearish/bullish sentiment proxy
- IV percentile — goedkoop vs. duur opties

Data bronnen:
1. FMP options data (betaald plan)
2. CBOE free data (markt-niveau VIX + P/C ratio)
3. Berekend vanuit price data als opties niet beschikbaar zijn

Signaal logica:
  Hoge call volume + lage IV → bullish (goedkoop calls inslaan)
  Hoge put volume + hoge IV → bearish (institutioneel hedgen)
  Call sweep boven ask → agressief bullish (smart money)
  Put sweep onder bid → agressief bearish (smart money)
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

from agents.base.quant_agent import BaseQuantAgent
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import SignalPayload, SignalsReadyMessage

logger = logging.getLogger(__name__)

CBOE_PC_RATIO_URL = "https://www.cboe.com/us/options/market_statistics/daily/"


class OptionsFlowAgent(BaseQuantAgent):
    agent_id_default = "options_flow"

    # Drempelwaarden voor unusual activity
    UNUSUAL_VOLUME_MULTIPLIER = 3.0    # volume > 3x gemiddelde OI = unusual
    SWEEP_MIN_SIZE = 500               # minimum contracts voor sweep detectie
    IV_PERCENTILE_BULLISH = 25         # IV < 25th percentile = goedkope calls
    IV_PERCENTILE_BEARISH = 75         # IV > 75th percentile = dure puts (hedging)

    def __init__(self, bus: MessageBus, fmp=None) -> None:
        super().__init__(self.agent_id_default, bus)
        self._fmp = fmp
        self._market_pc_ratio: float = 1.0        # markt put/call ratio
        self._iv_history: dict[str, list[float]] = {}  # ticker -> [iv waarden]

    async def run(self) -> None:
        while not self._stop_event.is_set():
            await self._fetch_market_pc_ratio()
            await self._analyze_universe()
            await self.sleep_until_stop(900)  # elke 15 min

    # ─── Markt-niveau P/C ratio (CBOE, gratis) ────────────────────

    async def _fetch_market_pc_ratio(self) -> None:
        """CBOE total put/call ratio — markt sentiment barometer."""
        try:
            # CBOE publiceert dagelijkse CSV
            from datetime import date
            today = date.today()
            url = f"https://cdn.cboe.com/data/us/options/market_statistics/options_put_call_ratios_{today.strftime('%Y%m%d')}.csv"
            resp = await self.run_in_process(_fetch_cboe_pc, url)
            if resp:
                self._market_pc_ratio = resp
                self._logger.debug("Market P/C ratio: %.2f", self._market_pc_ratio)
        except Exception as e:
            self._logger.debug("CBOE P/C fetch failed: %s", e)

    async def _analyze_universe(self) -> None:
        signals: list[SignalPayload] = []

        for ticker in self.cfg.universe[:30]:  # top 30 meest liquide
            try:
                signal = await self._analyze_ticker(ticker)
                if signal:
                    signals.append(signal)
            except Exception as e:
                self._logger.debug("Options flow failed for %s: %s", ticker, e)

        # Voeg markt-niveau signal toe
        market_signal = self._market_sentiment_signal()
        if market_signal != 0:
            signals.append(SignalPayload(
                ticker="SPY",
                signal_type="options_flow",
                value=market_signal,
                confidence=0.7,
                rationale=f"Market P/C ratio: {self._market_pc_ratio:.2f} ({'bearish' if self._market_pc_ratio > 1.2 else 'bullish' if self._market_pc_ratio < 0.8 else 'neutral'})",
                metadata={"market_pc_ratio": self._market_pc_ratio},
            ))

        if signals:
            msg = SignalsReadyMessage(
                sender_agent_id=self.agent_id,
                signals=signals,
                regime="options_flow",
            )
            await self.bus.publish(topics.OPTIONS_FLOW_SIGNAL, msg)

    async def _analyze_ticker(self, ticker: str) -> SignalPayload | None:
        if not self._fmp:
            return self._estimate_from_price(ticker)

        # FMP options chain
        try:
            options_data = self._fmp._get(f"v3/options/{ticker}", version=3)
            if not options_data:
                return self._estimate_from_price(ticker)
            return self._score_options_chain(ticker, options_data)
        except Exception:
            return self._estimate_from_price(ticker)

    def _score_options_chain(self, ticker: str, chain: list[dict]) -> SignalPayload | None:
        """Score options chain voor unusual activity."""
        if not chain:
            return None

        df = pd.DataFrame(chain)
        if df.empty or "optionType" not in df.columns:
            return None

        calls = df[df["optionType"].str.lower() == "call"]
        puts = df[df["optionType"].str.lower() == "put"]

        call_volume = calls["volume"].sum() if "volume" in calls.columns else 0
        put_volume = puts["volume"].sum() if "volume" in puts.columns else 0
        total_volume = call_volume + put_volume

        if total_volume == 0:
            return None

        pc_ratio = put_volume / (call_volume + 1e-10)
        call_pct = call_volume / total_volume

        # IV skew: put IV vs call IV (bearish skew = puts duurder)
        call_iv = calls["impliedVolatility"].mean() if "impliedVolatility" in calls.columns else 0
        put_iv = puts["impliedVolatility"].mean() if "impliedVolatility" in puts.columns else 0
        iv_skew = put_iv - call_iv  # positief = bearish skew

        # Update IV history voor percentile berekening
        if ticker not in self._iv_history:
            self._iv_history[ticker] = []
        avg_iv = (call_iv + put_iv) / 2
        if avg_iv > 0:
            self._iv_history[ticker].append(avg_iv)
            if len(self._iv_history[ticker]) > 252:
                self._iv_history[ticker] = self._iv_history[ticker][-252:]

        iv_percentile = self._get_iv_percentile(ticker, avg_iv)

        # Unusual volume detectie
        unusual_calls = self._detect_unusual_volume(calls)
        unusual_puts = self._detect_unusual_volume(puts)

        # Score samenstellen
        score = 0.0
        rationale_parts = []

        # P/C ratio component
        if pc_ratio < 0.5:
            score += 0.4
            rationale_parts.append(f"P/C={pc_ratio:.2f} (bullish)")
        elif pc_ratio > 1.5:
            score -= 0.4
            rationale_parts.append(f"P/C={pc_ratio:.2f} (bearish)")

        # IV skew component
        if iv_skew > 0.05:
            score -= 0.2
            rationale_parts.append(f"IV skew={iv_skew:.2f} (bearish)")
        elif iv_skew < -0.05:
            score += 0.2
            rationale_parts.append(f"IV skew={iv_skew:.2f} (bullish)")

        # Unusual activity component
        if unusual_calls > 0 and pc_ratio < 1.0:
            score += 0.3
            rationale_parts.append(f"Unusual call volume ({unusual_calls} contracts)")
        if unusual_puts > 0 and pc_ratio > 1.0:
            score -= 0.3
            rationale_parts.append(f"Unusual put volume ({unusual_puts} contracts)")

        # IV percentile component (laag IV + bullish flow = koopkans)
        if iv_percentile < self.IV_PERCENTILE_BULLISH and score > 0:
            score += 0.1
            rationale_parts.append(f"IV cheap (pct={iv_percentile:.0f})")
        elif iv_percentile > self.IV_PERCENTILE_BEARISH and score < 0:
            score -= 0.1
            rationale_parts.append(f"IV elevated (pct={iv_percentile:.0f})")

        score = max(-1.0, min(1.0, score))
        confidence = min(abs(score) * 1.5, 0.85)

        if abs(score) < 0.15:
            return None  # te zwak signaal

        return SignalPayload(
            ticker=ticker,
            signal_type="options_flow",
            value=score,
            confidence=confidence,
            rationale=" | ".join(rationale_parts) if rationale_parts else "options_flow",
            metadata={
                "pc_ratio": round(pc_ratio, 3),
                "iv_skew": round(iv_skew, 4),
                "iv_percentile": round(iv_percentile, 1),
                "unusual_calls": unusual_calls,
                "unusual_puts": unusual_puts,
                "call_volume": int(call_volume),
                "put_volume": int(put_volume),
            },
        )

    def _estimate_from_price(self, ticker: str) -> SignalPayload | None:
        """
        Proxy options signal vanuit prijs data als echte options data niet beschikbaar.
        Gebruikt markt P/C ratio + short interest als proxies.
        """
        # Gebruik enkel markt P/C als proxy
        if self._market_pc_ratio > 1.3:
            return SignalPayload(
                ticker=ticker,
                signal_type="options_flow",
                value=-0.2,
                confidence=0.3,
                rationale=f"Market P/C={self._market_pc_ratio:.2f} — bearish (proxy)",
            )
        elif self._market_pc_ratio < 0.7:
            return SignalPayload(
                ticker=ticker,
                signal_type="options_flow",
                value=0.2,
                confidence=0.3,
                rationale=f"Market P/C={self._market_pc_ratio:.2f} — bullish (proxy)",
            )
        return None

    def _get_iv_percentile(self, ticker: str, current_iv: float) -> float:
        history = self._iv_history.get(ticker, [])
        if len(history) < 20:
            return 50.0
        return float(np.percentile(history, 50) / current_iv * 50)

    @staticmethod
    def _detect_unusual_volume(options_df: pd.DataFrame) -> int:
        """Returns totaal unusual volume (volume > 3x open interest)."""
        if options_df.empty or "volume" not in options_df.columns or "openInterest" not in options_df.columns:
            return 0
        unusual = options_df[
            (options_df["volume"] > options_df["openInterest"] * OptionsFlowAgent.UNUSUAL_VOLUME_MULTIPLIER)
            & (options_df["volume"] > OptionsFlowAgent.SWEEP_MIN_SIZE)
        ]
        return int(unusual["volume"].sum())

    def _market_sentiment_signal(self) -> float:
        """Vertaal markt P/C ratio naar signaal voor SPY/markt overlay."""
        if self._market_pc_ratio > 1.5:
            return -0.6  # extreme fear, contrarian = licht bullish? Nee — volg flow
        elif self._market_pc_ratio > 1.2:
            return -0.3
        elif self._market_pc_ratio < 0.7:
            return 0.5   # iedereen koopt calls = overheat, voorzichtig
        elif self._market_pc_ratio < 0.85:
            return 0.3
        return 0.0


def _fetch_cboe_pc(url: str) -> float | None:
    """Fetch CBOE P/C ratio (run in process pool)."""
    try:
        resp = requests.get(url, timeout=5)
        if resp.status_code != 200:
            return None
        lines = resp.text.strip().split("\n")
        for line in reversed(lines):
            parts = line.split(",")
            if len(parts) >= 3:
                try:
                    return float(parts[2])  # Total P/C ratio
                except ValueError:
                    continue
    except Exception:
        pass
    return None
