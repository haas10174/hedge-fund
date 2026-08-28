"""
Event-driven backtest engine.

Architectuur:
  DataFeed → [bar by bar] → BacktestEngine
                                ├── Quant agents (synchronous compute)
                                ├── Broker (order simulatie)
                                └── PerformanceTracker

Bewuste vereenvoudiging vs live:
  - LLM agents worden NIET aangeroepen in backtest (te traag + kosten)
  - Alpha generator draait in pure-quant modus
  - Compliance = rule-based check, geen LLM
  - Regime detector update per bar

Pipeline per bar:
  1. Data beschikbaar stellen (prices_up_to, returns_up_to)
  2. Regime detector → huidig regime
  3. Factor model → factor scores
  4. Technical analysis → technische scores
  5. Alpha generator (quant stage only) → alpha scores
  6. Portfolio optimizer → target gewichten
  7. Risk checks → positie limieten
  8. Broker → orders plaatsen (gefilled volgende bar open)
  9. Fills verwerken
  10. NAV + metrics bijwerken
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import sys
import numpy as np
import pandas as pd

from backtest.broker import BacktestBroker, BacktestOrder
from backtest.data_feed import Bar, DataFeedConfig, HistoricalDataFeed
from backtest.metrics import PerformanceReport, compute_metrics
from config.settings import settings

logger = logging.getLogger(__name__)

# Langste terugblik van welke indicator dan ook (12-1 momentum, 52w high,
# 252-daagse covariantie) plus marge voor het inlopen van rolling vensters.
LOOKBACK_BARS = 300


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    commission_per_share: float = 0.005
    tob_rate: float = 0.0035
    spread_bps: float = 5.0
    market_impact_eta: float = 0.1
    allow_short: bool = False
    max_position_pct: float = 0.05
    rebalance_threshold: float = 0.02
    kelly_fraction: float = 0.25
    benchmark_ticker: str = "SPY"

    # Welke alpha componenten gebruiken
    use_momentum: bool = True
    use_value: bool = True
    use_quality: bool = True
    use_low_vol: bool = True
    use_technical: bool = True
    use_pairs: bool = False    # extra berekening

    # ─── Globale sessie-overlay (Azië / Europa) ───────────────────
    # Azië en Europa sluiten voordat de VS opent, dus hun dagrange en
    # high/low-breakouts zijn bruikbare informatie op het moment dat wij
    # onze orders voor de volgende Amerikaanse open indienen.
    use_global_sessions: bool = True
    session_sensitivity: float = 0.45      # hoe hard risk-on/off de exposure stuurt
    session_min_gross: float = 0.35        # ondergrens bruto-exposure bij risk-off
    session_max_gross: float = 1.00        # bovengrens (geen leverage)
    session_smoothing_days: int = 3        # demping tegen ruis en turnover
    session_tilt_strength: float = 0.50    # hoe hard de factorweging kantelt
    session_gross_step: float = 0.10       # exposure in stappen: rem op turnover

    # Voortgang wegschrijven zodat het dashboard een lopende run kan volgen.
    progress_path: str | None = None
    progress_every: int = 21               # ~1x per handelsmaand
    session_sources: tuple[str, ...] = ("cache", "stooq", "yfinance")

    # Factor gewichten
    momentum_weight: float = 0.30
    value_weight: float = 0.20
    quality_weight: float = 0.25
    low_vol_weight: float = 0.15
    technical_weight: float = 0.10


class BacktestEngine:
    """
    Voert een volledige backtest uit op historische data.
    Gebruik: engine.run() → PerformanceReport
    """

    def __init__(
        self,
        feed: HistoricalDataFeed,
        config: BacktestConfig | None = None,
    ) -> None:
        self.feed = feed
        self.cfg = config or BacktestConfig()
        self.broker = BacktestBroker(
            initial_cash=self.cfg.initial_capital,
            commission_per_share=self.cfg.commission_per_share,
            tob_rate=self.cfg.tob_rate,
            spread_bps=self.cfg.spread_bps,
            market_impact_eta=self.cfg.market_impact_eta,
            allow_short=self.cfg.allow_short,
            max_position_pct=self.cfg.max_position_pct,
        )

        # State
        self._current_regime: str = "low_vol_range"
        self._hmm_model = None
        self._hmm_label_map: dict[int, str] = {}
        self._factor_scores: pd.DataFrame | None = None
        self._overlay = None
        self._session_features: pd.DataFrame | None = None
        self._gross_history: list[tuple[Any, float]] = []
        self.nav_series: pd.Series | None = None
        self.benchmark_series: pd.Series | None = None
        self._technical_scores: pd.Series | None = None
        self._target_weights: dict[str, float] = {}

        # Logging
        self._bar_count = 0
        self._rebalance_count = 0
        self._start_time = 0.0

    def run(self, verbose: bool = True) -> PerformanceReport:
        """
        Voert de volledige backtest uit.
        Geeft PerformanceReport terug met alle metrics.
        """
        self._check_rebalance_sanity()
        self._start_time = time.time()
        tickers = self.feed.tickers
        benchmark = self.cfg.benchmark_ticker

        if self.cfg.use_global_sessions:
            self._build_session_overlay(verbose=verbose)

        if verbose:
            logger.info("=" * 55)
            logger.info("BACKTEST START")
            logger.info("  Universe:  %d tickers", len(tickers))
            logger.info("  Period:    %s → %s", self.feed.config.start, self.feed.config.end)
            logger.info("  Warmup:    %d bars", self.feed.config.warmup_bars)
            logger.info("  Capital:   $%.0f", self.cfg.initial_capital)
            logger.info("=" * 55)

        # Benchmark: apart meegeleverd door de feed, buiten het universum.
        benchmark_prices: pd.Series | None = getattr(self.feed, "benchmark", None)
        if benchmark_prices is None and benchmark in tickers:
            benchmark_prices = self.feed._prices[benchmark]

        for bar in self.feed:
            self._bar_count += 1
            in_warmup = self.feed.in_warmup(bar.bar_index)

            # ── Fills van vorige bar verwerken ────────────────────
            if bar.bar_index > 0:
                adv = self.feed._volumes.iloc[bar.bar_index] if bar.bar_index < len(self.feed._volumes) else None
                fills = self.broker.process_fills(bar, adv)
                if fills and verbose:
                    for f in fills:
                        logger.debug(
                            "  FILL %s %s x%d @ $%.2f (commission=$%.2f, TOB=$%.2f)",
                            f.side.upper(), f.ticker, f.shares, f.fill_price, f.commission, f.tob_tax,
                        )

            # ── In warmup: alleen data opbouwen ───────────────────
            if in_warmup:
                if bar.bar_index % 50 == 0 and verbose:
                    logger.info("  Warmup: bar %d/%d", bar.bar_index, self.feed.config.warmup_bars)
                continue

            # ── Regime detectie ───────────────────────────────────
            # Geen enkele indicator kijkt verder terug dan 252 bars, dus het
            # venster wordt daar (met marge) op begrensd.
            returns = self.feed.returns_up_to(bar.bar_index, window=LOOKBACK_BARS)
            self._current_regime = self._detect_regime(returns, bar.bar_index)

            # ── Factor scores ─────────────────────────────────────
            prices_so_far = self.feed.prices_up_to(bar.bar_index, window=LOOKBACK_BARS)
            self._factor_scores = self._compute_factors(prices_so_far, returns)

            # ── Technische scores ─────────────────────────────────
            if self.cfg.use_technical:
                self._technical_scores = self._compute_technical(prices_so_far)

            # ── Alpha generatie (met sessie-tilt) ─────────────────
            factor_tilt = (
                self._overlay.factor_tilt(bar.date)
                if self._overlay is not None and self._overlay.available
                else None
            )
            alpha_scores = self._compute_alpha(returns, factor_tilt)
            if alpha_scores.empty:
                continue

            # ── Portfolio optimalisatie ───────────────────────────
            new_weights = self._optimize_portfolio(alpha_scores, returns)
            if not new_weights:
                continue

            # ── Risk checks ───────────────────────────────────────
            new_weights = self._apply_risk_limits(new_weights)

            # ── Sessie-overlay: bruto-exposure sturen ─────────────
            # Een zwakke Aziatische sessie (close tegen de dag-low, breakout
            # omlaag, brede range) schuift kapitaal naar cash vóór de VS opent.
            gross = 1.0
            if self._overlay is not None and self._overlay.available:
                gross = self._overlay.gross_exposure(bar.date)
                if gross != 1.0:
                    new_weights = {t: w * gross for t, w in new_weights.items()}
            self._gross_history.append((bar.date, gross))

            # ── Rebalancing drempel ───────────────────────────────
            current_weights = self.broker.get_weights(bar.close)
            if self._needs_rebalance(current_weights, new_weights):
                self.broker.submit_target_weights(new_weights, bar.close, bar.bar_index)
                self._target_weights = new_weights
                self._rebalance_count += 1

            # ── Voortgang loggen ──────────────────────────────────
            eval_bar = bar.bar_index - self.feed.config.warmup_bars
            if self.cfg.progress_path and eval_bar % self.cfg.progress_every == 0:
                self._write_progress(bar, eval_bar)

            if eval_bar % 63 == 0 and verbose and eval_bar > 0:
                nav = self.broker.get_nav(bar.close)
                ret = (nav / self.cfg.initial_capital - 1) * 100
                logger.info(
                    "  [%s] bar=%d | NAV=$%.0f (%+.1f%%) | regime=%s | rebalances=%d",
                    bar.date.date(), eval_bar, nav, ret, self._current_regime, self._rebalance_count,
                )

        # ── Laatste fills verwerken ───────────────────────────────
        last_prices = self.feed._prices.iloc[-1]
        final_nav = self.broker.get_nav(last_prices)

        elapsed = time.time() - self._start_time
        if verbose:
            logger.info("=" * 55)
            logger.info("BACKTEST COMPLETE in %.1fs", elapsed)
            logger.info("  Final NAV:    $%.0f", final_nav)
            logger.info("  Total trades: %d", len(self.broker.fills))
            logger.info("  Rebalances:   %d", self._rebalance_count)
            if self._gross_history:
                gross = pd.Series([g for _, g in self._gross_history])
                logger.info(
                    "  Gross exposure: gem=%.2f min=%.2f | %.0f%% van de dagen defensief",
                    gross.mean(), gross.min(), 100 * (gross < 0.99).mean(),
                )

        # ── Performance report genereren ─────────────────────────
        eval_start = self.feed.eval_start_date
        nav_series = self.broker.get_nav_series(since=eval_start)
        if len(nav_series) == 0:
            nav_series = pd.Series([self.cfg.initial_capital, final_nav])

        # Benchmark op exact dezelfde handelsdagen als de NAV-reeks, zodat
        # beta en alpha op werkelijk uitgelijnde returns berekend worden.
        bench_series = None
        if benchmark_prices is not None and isinstance(nav_series.index, pd.DatetimeIndex):
            bench_series = benchmark_prices.reindex(nav_series.index).ffill().dropna()
            if len(bench_series) > 1:
                bench_series = bench_series / bench_series.iloc[0] * self.cfg.initial_capital
            else:
                bench_series = None

        self.nav_series = nav_series
        self.benchmark_series = bench_series
        if self.cfg.progress_path:
            self._write_progress(None, self.feed.eval_bars, done=True)

        report = compute_metrics(
            nav_series=nav_series,
            fills=self.broker.fills,
            benchmark_prices=bench_series,
            initial_capital=self.cfg.initial_capital,
            start_date=self.feed.config.start,
            end_date=self.feed.config.end,
        )

        if verbose:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout, "reconfigure") else None
            print("\n" + report.summary())

        return report

    def _check_rebalance_sanity(self) -> None:
        """
        Waarschuwt wanneer de rebalance-drempel de strategie stil legt.

        Een positie is gecapt op max_position_pct, dus haar gewicht kan nooit
        verder dan dat van het doel afwijken. Staat de drempel daar op of
        boven, dan wordt hij nooit geraakt: de backtest draait door, plaatst
        geen enkele order en levert een vlakke NAV op zonder foutmelding.

        Empirisch (20 jaar, 100 tickers): drempel 2% -> 15.614 transacties en
        4,19% kostendrag per jaar; 5% -> 1.444 transacties, 0,41% drag en een
        hoger rendement; 10% -> nul transacties.
        """
        thr, cap = self.cfg.rebalance_threshold, self.cfg.max_position_pct
        if thr >= cap:
            logger.warning(
                "rebalance_threshold (%.1f%%) >= max_position_pct (%.1f%%): een positie "
                "kan nooit zo ver van haar doel afwijken, dus er wordt niet gehandeld. "
                "Kies een drempel ruim onder %.1f%%.",
                thr * 100, cap * 100, cap * 100,
            )
        elif thr > cap * 0.8:
            logger.warning(
                "rebalance_threshold (%.1f%%) ligt dicht bij max_position_pct (%.1f%%); "
                "de strategie handelt dan nog nauwelijks.",
                thr * 100, cap * 100,
            )

    # ─── Sessie-overlay ───────────────────────────────────────────

    def _build_session_overlay(self, verbose: bool = True) -> None:
        """
        Bouwt de Azië/Europa-overlay en legt hem op de Amerikaanse
        handelskalender. Faalt dit (geen data, geen netwerk), dan draait de
        backtest gewoon door zonder overlay in plaats van af te breken.
        """
        try:
            from backtest.global_sessions import (
                SessionOverlay,
                align_to_trading_days,
                build_session_features,
            )

            trading_days = self.feed.trading_days
            raw = build_session_features(
                start=str(trading_days[0].date()),
                end=str(trading_days[-1].date()),
                sources=tuple(self.cfg.session_sources),
            )
            aligned = align_to_trading_days(raw, trading_days)
            self._session_features = aligned

            self._overlay = SessionOverlay(
                aligned,
                smoothing_days=self.cfg.session_smoothing_days,
                min_gross=self.cfg.session_min_gross,
                max_gross=self.cfg.session_max_gross,
                sensitivity=self.cfg.session_sensitivity,
                tilt_strength=self.cfg.session_tilt_strength,
                step=self.cfg.session_gross_step,
            )
            if verbose:
                logger.info("  %s", self._overlay.describe())

        except Exception as e:
            logger.warning(
                "Sessie-overlay niet beschikbaar (%s) — backtest draait zonder "
                "Azië/Europa-signaal", e,
            )
            self._overlay = None

    def session_diagnostics(self) -> pd.DataFrame:
        """Per handelsdag: risk-on score, gekozen bruto-exposure en de
        onderliggende Aziatische range-features. Voor inspectie achteraf."""
        if not self._gross_history:
            return pd.DataFrame()
        df = pd.DataFrame(self._gross_history, columns=["date", "gross_exposure"])
        df = df.set_index("date")
        if self._session_features is not None:
            cols = [
                c for c in [
                    "risk_on", "asia_range_pos", "asia_breakout_breadth",
                    "asia_breadth", "asia_vol_z", "europe_range_pos",
                ] if c in self._session_features.columns
            ]
            df = df.join(self._session_features[cols], how="left")
        return df

    def _write_progress(self, bar, eval_bar: int, done: bool = False) -> None:
        """
        Schrijft de voortgang naar een klein JSON-bestand dat het dashboard
        pollt. Een mislukte schrijfactie mag de backtest nooit afbreken.
        """
        import json

        try:
            total = max(self.feed.eval_bars, 1)
            payload = {
                "done": done,
                "pct": round(100.0 * min(eval_bar, total) / total, 1),
                "bar": int(eval_bar),
                "total_bars": int(total),
                "rebalances": self._rebalance_count,
                "trades": len(self.broker.fills),
                "updated_at": time.time(),
                "elapsed_s": round(time.time() - self._start_time, 1),
            }
            if bar is not None:
                payload["date"] = str(bar.date.date())
                nav = self.broker.get_nav(bar.close)
                payload["nav"] = round(float(nav), 2)
                payload["return_pct"] = round(nav / self.cfg.initial_capital - 1, 6)
                payload["regime"] = str(self._current_regime)
                if self._gross_history:
                    payload["gross_exposure"] = round(self._gross_history[-1][1], 3)
            with open(self.cfg.progress_path, "w") as f:
                json.dump(payload, f)
        except Exception as e:
            logger.debug("Voortgang schrijven mislukt: %s", e)

    def equity_curve(self) -> pd.DataFrame:
        """
        Het volledige verloop per handelsdag: portefeuillewaarde, benchmark,
        drawdown, gekozen bruto-exposure en de onderliggende sessie-features.
        Dit is wat het dashboard tekent.
        """
        if self.nav_series is None or self.nav_series.empty:
            return pd.DataFrame()

        df = pd.DataFrame({"nav": self.nav_series})
        df["return_pct"] = df["nav"] / df["nav"].iloc[0] - 1

        running_max = df["nav"].cummax()
        df["drawdown"] = df["nav"] / running_max - 1

        if self.benchmark_series is not None and not self.benchmark_series.empty:
            bench = self.benchmark_series.reindex(df.index).ffill()
            df["benchmark"] = bench
            df["benchmark_return_pct"] = bench / bench.iloc[0] - 1

        diag = self.session_diagnostics()
        if not diag.empty:
            df = df.join(diag, how="left")

        df.index.name = "date"
        return df

    # ─── Interne compute methoden ─────────────────────────────────

    def _detect_regime(self, returns: pd.DataFrame, bar_idx: int) -> str:
        if len(returns) < 60:
            return "low_vol_range"
        try:
            from hmmlearn.hmm import GaussianHMM
            from config.constants import Regime

            # Feature vector: [return, vol, momentum]
            port_ret = returns.tail(252).mean(axis=1)
            vol = port_ret.rolling(20).std().bfill()
            mom = port_ret.rolling(60).sum().fillna(0)

            features = np.column_stack([port_ret.values, vol.values, mom.values])
            mu = features.mean(0)
            sigma = features.std(0) + 1e-8
            features_norm = (features - mu) / sigma

            if self._hmm_model is None or bar_idx % 63 == 0:
                model = GaussianHMM(n_components=4, covariance_type="full", n_iter=100, random_state=42)
                model.fit(features_norm)
                self._hmm_model = model

                means = model.means_
                vol_idx = 1
                high_vol_state = int(np.argmax(means[:, vol_idx]))
                ret_idx = 0
                remaining = [i for i in range(4) if i != high_vol_state]
                remaining.sort(key=lambda i: means[i, ret_idx], reverse=True)

                self._hmm_label_map = {high_vol_state: Regime.HIGH_VOL_MEAN_REVERT}
                if remaining:
                    self._hmm_label_map[remaining[0]] = Regime.BULL_TRENDING
                if len(remaining) > 1:
                    self._hmm_label_map[remaining[-1]] = Regime.BEAR_TRENDING
                for i in remaining[1:-1]:
                    self._hmm_label_map[i] = Regime.LOW_VOL_RANGE

            states = self._hmm_model.predict(features_norm)
            current_state = int(states[-1])
            return self._hmm_label_map.get(current_state, "low_vol_range")

        except Exception:
            return self._current_regime

    def _compute_factors(self, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        if len(prices) < 21:
            return pd.DataFrame()
        scores: dict[str, pd.Series] = {}

        # Momentum: 12-1 maand return
        if len(prices) >= 252 and self.cfg.use_momentum:
            mom = prices.iloc[-21] / prices.iloc[-252] - 1
            scores["momentum"] = self._zscore(mom)

        # Low volatility
        if self.cfg.use_low_vol and len(returns) >= 60:
            vol_60 = returns.tail(60).std()
            scores["low_vol"] = self._zscore(-vol_60)

        # Value proxy: inverse 52w high (mean-reversion component)
        if self.cfg.use_value and len(prices) >= 252:
            high_52w = prices.tail(252).max()
            val_proxy = -(prices.iloc[-1] / high_52w)  # lagere prijs vs high = "waardevoller"
            scores["value"] = self._zscore(val_proxy)

        # Quality proxy: price momentum stability (Sharpe-like)
        if self.cfg.use_quality and len(returns) >= 60:
            recent_ret = returns.tail(60)
            quality = recent_ret.mean() / (recent_ret.std() + 1e-8)
            scores["quality"] = self._zscore(quality)

        if not scores:
            return pd.DataFrame()

        return pd.DataFrame(scores)

    def _compute_technical(self, prices: pd.DataFrame) -> pd.Series:
        if len(prices) < 50:
            return pd.Series(dtype=float)
        # Alleen de laatste waarde van elke indicator wordt gebruikt; een
        # venster van 60 bars volstaat voor RSI(14), MA20/MA50 en momentum(20).
        prices = prices.tail(80)
        composite = pd.Series(0.0, index=prices.columns)

        # RSI signal
        delta = prices.diff()
        up = delta.clip(lower=0).rolling(14).mean()
        down = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = 100 - 100 / (1 + up / (down + 1e-10))
        composite += (50 - rsi.iloc[-1]) / 50 * 0.4

        # MA crossover
        ma20 = prices.rolling(20).mean().iloc[-1]
        ma50 = prices.rolling(50).mean().iloc[-1]
        composite += np.sign(ma20 - ma50) * 0.3

        # Momentum 20d
        mom_20 = prices.pct_change(20).iloc[-1]
        composite += self._zscore(mom_20) * 0.3

        return composite

    def _compute_alpha(
        self,
        returns: pd.DataFrame,
        factor_tilt: dict[str, float] | None = None,
    ) -> pd.Series:
        if self._factor_scores is None or self._factor_scores.empty:
            return pd.Series(dtype=float)

        factors = self._factor_scores
        weights = {
            "momentum": self.cfg.momentum_weight,
            "value": self.cfg.value_weight,
            "quality": self.cfg.quality_weight,
            "low_vol": self.cfg.low_vol_weight,
        }

        # Bij risk-off verschuift gewicht van momentum naar low-vol en quality.
        if factor_tilt:
            weights = {k: v * factor_tilt.get(k, 1.0) for k, v in weights.items()}

        alpha = pd.Series(0.0, index=factors.index)
        total_w = 0.0
        for factor, w in weights.items():
            if factor in factors.columns:
                alpha += factors[factor] * w
                total_w += w

        if total_w > 0:
            alpha = alpha / total_w

        # Technische overlay
        if self._technical_scores is not None and self.cfg.use_technical:
            common = alpha.index.intersection(self._technical_scores.index)
            alpha.loc[common] = alpha.loc[common] * 0.8 + self._technical_scores.loc[common] * 0.2

        return alpha.dropna()

    def _optimize_portfolio(
        self, alpha_scores: pd.Series, returns: pd.DataFrame
    ) -> dict[str, float]:
        from config.constants import Regime, REGIME_OPTIMIZER, OptimizerMode

        mode = REGIME_OPTIMIZER.get(self._current_regime, OptimizerMode.HRP)
        common = alpha_scores.index.intersection(returns.columns)
        if len(common) < 5:
            return {}

        ret = returns[common].tail(252).dropna(axis=1)
        tickers = ret.columns.tolist()
        scores = alpha_scores.reindex(tickers).fillna(0)

        try:
            if mode == OptimizerMode.HRP:
                from agents.quant.portfolio_optimizer import _hrp
                weights = _hrp(ret.values, tickers)
            elif mode == OptimizerMode.RISK_PARITY:
                from agents.quant.portfolio_optimizer import _risk_parity
                weights = _risk_parity(ret.values, tickers)
            elif mode == OptimizerMode.BLACK_LITTERMAN:
                from agents.quant.portfolio_optimizer import _black_litterman
                weights = _black_litterman(ret.values, scores.tolist(), tickers)
            else:
                from agents.quant.portfolio_optimizer import _mvo
                weights = _mvo(ret.values, scores.tolist(), tickers)
        except Exception as e:
            logger.debug("Optimizer failed (%s): %s — using equal weight", mode, e)
            n = len(tickers)
            weights = {t: 1.0 / n for t in tickers}

        # Long-only: verwijder negatieve gewichten
        weights = {t: max(0.0, w) for t, w in weights.items()}

        # Alpha tilt: overweeg hoge alpha, onderweeg lage
        for t in list(weights.keys()):
            tilt = scores.get(t, 0) * 0.005  # kleine tilt
            weights[t] = max(0.001, weights[t] + tilt)

        total = sum(weights.values())
        if total > 0:
            weights = {t: w / total for t, w in weights.items()}

        return weights

    def _apply_risk_limits(self, weights: dict[str, float]) -> dict[str, float]:
        """Positie limieten afdwingen."""
        capped = {t: min(w, self.cfg.max_position_pct) for t, w in weights.items()}
        total = sum(capped.values())
        if total > 0:
            return {t: w / total for t, w in capped.items()}
        return capped

    def _needs_rebalance(
        self,
        current: dict[str, float],
        target: dict[str, float],
    ) -> bool:
        """Rebalanceer alleen als afwijking > drempel."""
        all_tickers = set(current.keys()) | set(target.keys())
        for t in all_tickers:
            delta = abs(target.get(t, 0.0) - current.get(t, 0.0))
            if delta > self.cfg.rebalance_threshold:
                return True
        return False

    @staticmethod
    def _zscore(series: pd.Series) -> pd.Series:
        mu, sigma = series.mean(), series.std()
        if sigma == 0:
            return series * 0
        return ((series - mu) / sigma).clip(-3, 3)
