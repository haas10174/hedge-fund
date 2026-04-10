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
        self._start_time = time.time()
        tickers = self.feed.tickers
        benchmark = self.cfg.benchmark_ticker

        if verbose:
            logger.info("=" * 55)
            logger.info("BACKTEST START")
            logger.info("  Universe:  %d tickers", len(tickers))
            logger.info("  Period:    %s → %s", self.feed.config.start, self.feed.config.end)
            logger.info("  Warmup:    %d bars", self.feed.config.warmup_bars)
            logger.info("  Capital:   $%.0f", self.cfg.initial_capital)
            logger.info("=" * 55)

        # Benchmark data ophalen
        benchmark_nav: list[float] = []
        benchmark_prices: pd.Series | None = None
        if benchmark in tickers:
            benchmark_prices_df = self.feed.prices_up_to(len(self.feed._prices) - 1)
            if benchmark in benchmark_prices_df.columns:
                benchmark_prices = benchmark_prices_df[benchmark]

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
            returns = self.feed.returns_up_to(bar.bar_index)
            self._current_regime = self._detect_regime(returns, bar.bar_index)

            # ── Factor scores ─────────────────────────────────────
            prices_so_far = self.feed.prices_up_to(bar.bar_index)
            self._factor_scores = self._compute_factors(prices_so_far, returns)

            # ── Technische scores ─────────────────────────────────
            if self.cfg.use_technical:
                self._technical_scores = self._compute_technical(prices_so_far)

            # ── Alpha generatie ───────────────────────────────────
            alpha_scores = self._compute_alpha(returns)
            if alpha_scores.empty:
                continue

            # ── Portfolio optimalisatie ───────────────────────────
            new_weights = self._optimize_portfolio(alpha_scores, returns)
            if not new_weights:
                continue

            # ── Risk checks ───────────────────────────────────────
            new_weights = self._apply_risk_limits(new_weights)

            # ── Rebalancing drempel ───────────────────────────────
            current_weights = self.broker.get_weights(bar.close)
            if self._needs_rebalance(current_weights, new_weights):
                self.broker.submit_target_weights(new_weights, bar.close, bar.bar_index)
                self._target_weights = new_weights
                self._rebalance_count += 1

            # ── Benchmark NAV bijhouden ───────────────────────────
            if benchmark_prices is not None and benchmark in bar.close.index:
                benchmark_nav.append(float(bar.close[benchmark]))

            # ── Voortgang loggen ──────────────────────────────────
            eval_bar = bar.bar_index - self.feed.config.warmup_bars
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

        # ── Performance report genereren ─────────────────────────
        nav_series = self.broker.get_nav_series()
        if len(nav_series) == 0:
            nav_series = pd.Series([self.cfg.initial_capital, final_nav])

        bench_series = pd.Series(benchmark_nav) if benchmark_nav else None
        if bench_series is not None and len(bench_series) > 1:
            bench_series = bench_series / bench_series.iloc[0] * self.cfg.initial_capital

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

    # ─── Interne compute methoden ─────────────────────────────────

    def _detect_regime(self, returns: pd.DataFrame, bar_idx: int) -> str:
        if len(returns) < 60:
            return "low_vol_range"
        try:
            from hmmlearn.hmm import GaussianHMM
            from config.constants import Regime

            # Feature vector: [return, vol, momentum]
            port_ret = returns.mean(axis=1).tail(252)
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
            mom = prices.iloc[-252] / prices.iloc[-21] - 1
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

    def _compute_alpha(self, returns: pd.DataFrame) -> pd.Series:
        if self._factor_scores is None or self._factor_scores.empty:
            return pd.Series(dtype=float)

        factors = self._factor_scores
        weights = {
            "momentum": self.cfg.momentum_weight,
            "value": self.cfg.value_weight,
            "quality": self.cfg.quality_weight,
            "low_vol": self.cfg.low_vol_weight,
        }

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
