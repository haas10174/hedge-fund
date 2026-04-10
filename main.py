"""
AlphaEngine Hedge Fund — Main Orchestrator
Wires together all agents, data pipeline, scheduler, API, and dashboard.
"""
from __future__ import annotations

import asyncio
import logging
import signal
import sys
from datetime import datetime, timedelta

import structlog

from config.settings import settings
from messaging.bus import MessageBus

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("hedge_fund.main")


async def build_agents(bus: MessageBus) -> tuple[list, dict, object]:
    """Bouw alle agents en geef ook een agent-lookup terug voor data pipeline."""
    from agents.llm.cio import CIOAgent
    from agents.llm.compliance import ComplianceAgent
    from agents.llm.macro import MacroAgent
    from agents.llm.research import ResearchAgent
    from agents.llm.narrative_sentiment import NarrativeSentimentAgent
    from agents.quant.regime_detector import RegimeDetectorAgent
    from agents.quant.factor_model import FactorModelAgent
    from agents.quant.risk_manager import RiskManagerAgent
    from agents.quant.portfolio_optimizer import PortfolioOptimizerAgent
    from agents.quant.technical_analysis import TechnicalAnalysisAgent
    from agents.quant.earnings_event import EarningsEventAgent
    from agents.quant.options_flow import OptionsFlowAgent
    from agents.quant.win_rate_optimizer import WinRateOptimizerAgent
    from agents.quant.kalman_factor import KalmanFactorAgent
    from agents.quant.momentum_alpha import MomentumAlphaAgent
    from agents.quant.earnings_revision import EarningsRevisionAgent
    from agents.quant.short_squeeze import ShortSqueezeAgent
    from agents.quant.portfolio_attribution import PortfolioAttributionAgent
    from agents.quant.vol_target import VolTargetAgent
    from agents.quant.sharpe_monitor import SharpeMonitorAgent
    from agents.quant.daily_review import DailyReviewAgent
    from agents.hybrid.alpha_generator import AlphaGeneratorAgent
    from agents.hybrid.sentiment_aggregator import SentimentAggregatorAgent
    from agents.hybrid.pairs_trading import PairsTradingAgent
    from agents.hybrid.position_sizer import PositionSizerAgent
    from execution.broker.alpaca import AlpacaBroker, PaperSimulator
    from agents.quant.execution import ExecutionAgent
    from data.providers.fmp import FMPProvider

    # Broker
    if settings.paper_trading or not settings.alpaca_api_key:
        broker = PaperSimulator(initial_equity=100_000.0)
    else:
        broker = AlpacaBroker(
            settings.alpaca_api_key,
            settings.alpaca_api_secret,
            settings.alpaca_base_url,
        )
    await broker.connect()

    # FMP provider — gedeeld door agents die fundamentals nodig hebben
    fmp = FMPProvider(settings.fmp_api_key) if settings.fmp_api_key else None

    # Instantieer agents die prijsdata nodig hebben — bewaar referenties
    regime_agent    = RegimeDetectorAgent(bus)
    factor_agent    = FactorModelAgent(bus)
    risk_agent      = RiskManagerAgent(bus)
    optimizer_agent = PortfolioOptimizerAgent(bus)
    technical_agent = TechnicalAnalysisAgent(bus)
    kalman_agent    = KalmanFactorAgent(bus)
    momentum_agent  = MomentumAlphaAgent(bus)
    pairs_agent     = PairsTradingAgent(bus)
    squeeze_agent   = ShortSqueezeAgent(bus, fmp=fmp)
    research_agent  = ResearchAgent(bus)
    sentiment_agent = NarrativeSentimentAgent(bus)
    alpha_agent     = AlphaGeneratorAgent(bus)
    vol_target_agent  = VolTargetAgent(bus)
    sharpe_agent      = SharpeMonitorAgent(bus)
    review_agent      = DailyReviewAgent(bus)

    agents = [
        # LLM Agents
        CIOAgent(bus),
        ComplianceAgent(bus),
        MacroAgent(bus),
        research_agent,
        sentiment_agent,
        # Quant Agents
        regime_agent,
        factor_agent,
        risk_agent,
        optimizer_agent,
        technical_agent,
        # Hybrid Agents
        alpha_agent,
        SentimentAggregatorAgent(bus),
        pairs_agent,
        PositionSizerAgent(bus),
        # Execution
        ExecutionAgent(bus, broker),
        # Event & Flow
        EarningsEventAgent(bus, fmp=fmp),
        OptionsFlowAgent(bus, fmp=fmp),
        PortfolioAttributionAgent(bus),
        WinRateOptimizerAgent(bus),
        kalman_agent,
        momentum_agent,
        EarningsRevisionAgent(bus, fmp=fmp),
        squeeze_agent,
        vol_target_agent,
        sharpe_agent,
        review_agent,
    ]

    # Lookup voor data pipeline — welke agents krijgen welke data
    price_receivers = {
        "regime":    regime_agent,
        "factor":    factor_agent,
        "risk":      risk_agent,
        "optimizer": optimizer_agent,
        "technical": technical_agent,
        "kalman":    kalman_agent,
        "momentum":  momentum_agent,
        "pairs":     pairs_agent,
        "squeeze":    squeeze_agent,
        "sentiment":  sentiment_agent,
        "alpha":      alpha_agent,
        "vol_target": vol_target_agent,
        "sharpe":     sharpe_agent,
        "review":     review_agent,
    }

    return agents, price_receivers, broker


async def run_data_pipeline(bus: MessageBus, price_receivers: dict, broker) -> None:
    """
    Data pipeline — haalt prijzen op en pusht ze naar alle agents.
    Prijzen: altijd via yfinance (gratis, geen API key nodig).
    Fundamentals: via FMP stable/ endpoints (gratis tier).
    """
    import pandas as pd
    import yfinance as yf
    from data.providers.fmp import FMPProvider
    from data.providers.macro import MacroDataProvider
    from messaging import topics
    from datetime import date

    fmp          = FMPProvider(settings.fmp_api_key) if settings.fmp_api_key else None
    macro_provider = MacroDataProvider(settings.fred_api_key)

    cycle = 0
    while True:
        cycle += 1
        logger.info("Data pipeline cyclus %d — ophalen prijzen via yfinance...", cycle)
        try:
            end   = date.today().isoformat()
            start = (date.today() - timedelta(days=365 * 2)).isoformat()

            # ── Prijzen: yfinance (gratis, betrouwbaar) ─────────────────
            raw = yf.download(
                settings.universe, start=start, end=end,
                progress=False, auto_adjust=True,
            )
            prices = pd.DataFrame()
            if not raw.empty:
                prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
                prices = prices.apply(pd.to_numeric, errors="coerce")
                prices = prices.dropna(axis=1, thresh=int(len(prices) * 0.7))

            if not prices.empty:
                logger.info("Prijzen opgehaald: %d tickers x %d dagen",
                            len(prices.columns), len(prices))

                returns = prices.pct_change().dropna()

                # ── Regime detector: verwacht feature rows ──────────────
                for i in range(max(0, len(returns) - 5), len(returns)):
                    row = returns.iloc[i]
                    daily_ret    = float(row.mean())
                    realized_vol = float(row.std() * (252 ** 0.5))
                    if i >= 20:
                        mom_series   = (prices.iloc[i] / prices.iloc[i - 20]) - 1
                        momentum_20d = float(mom_series.mean())
                    else:
                        momentum_20d = 0.0
                    price_receivers["regime"].update_features([
                        daily_ret, realized_vol, 0.0, 0.0, 0.0, momentum_20d
                    ])

                # ── Overige agents: update_prices / update_returns ──────
                price_receivers["factor"].update_prices(prices)
                price_receivers["technical"].update_prices(prices)
                price_receivers["kalman"].update_prices(prices)
                price_receivers["momentum"].update_prices(prices)
                price_receivers["pairs"].update_prices(prices)
                price_receivers["squeeze"].update_prices(prices)
                price_receivers["risk"].update_returns(returns)
                price_receivers["optimizer"].update_returns(returns)
                price_receivers["vol_target"].update_returns(returns)
                price_receivers["sharpe"].update_returns(returns)
                price_receivers["review"].update_returns(returns)

                # ── Push latest prices to broker (voor paper simulator) ─
                latest_prices = {t: float(prices[t].iloc[-1]) for t in prices.columns}
                if hasattr(broker, "set_prices"):
                    broker.set_prices(latest_prices)

                # ── Nieuws via Alpaca News API — elke 15 min ─────────────
                if cycle % 3 == 1:  # elke 15 min (bij 5-min cycli)
                    try:
                        if hasattr(broker, "get_news"):
                            news_tickers = list(prices.columns)  # alle 35 tickers
                            news_by_ticker = await broker.get_news(news_tickers, limit=3)
                            count = 0
                            for ticker, articles in news_by_ticker.items():
                                if articles:
                                    price_receivers["sentiment"].add_articles(ticker, articles)
                                    price_receivers["alpha"].add_news(ticker, articles[0]["title"])
                                    count += len(articles)
                            if count:
                                logger.info("Alpaca nieuws: %d artikelen voor %d tickers",
                                            count, len([t for t, a in news_by_ticker.items() if a]))
                    except Exception as e:
                        logger.debug("Nieuws ophalen fout: %s", e)

                # ── Notify alle agents via bus ──────────────────────────
                await bus.publish(topics.DATA_UPDATED, {
                    "sender_agent_id": "data_pipeline",
                    "data_type":       "ohlcv",
                    "tickers":         list(prices.columns),
                    "start":           start,
                    "end":             end,
                    "bars":            len(prices),
                })

                # ── Fundamentals (FMP) — minder frequent ───────────────
                if fmp and cycle % 12 == 1:  # 1x per uur (bij 5-min cycli)
                    try:
                        sample = list(prices.columns)[:10]  # gratis tier: 10 per cyclus
                        fundamentals = fmp.get_fundamentals(sample)
                        price_receivers["factor"].update_fundamentals(fundamentals)
                        await bus.publish(topics.FUNDAMENTALS_UPDATED, {
                            "sender_agent_id": "data_pipeline",
                            "fundamentals":    fundamentals,
                        })
                        logger.info("Fundamentals opgehaald: %d tickers", len(fundamentals))
                    except Exception as e:
                        logger.warning("Fundamentals fout: %s", e)

            # ── Cross-asset signalen (VIX, yield curve) ──────────────
            macro_overlay = {}
            try:
                cross_tickers = ["^VIX", "^TNX", "^TYX"]
                cross_raw = yf.download(
                    cross_tickers, start=start, end=end,
                    progress=False, auto_adjust=True,
                )
                if not cross_raw.empty:
                    cross_close = (
                        cross_raw["Close"]
                        if isinstance(cross_raw.columns, pd.MultiIndex)
                        else cross_raw
                    )
                    cross_close = cross_close.apply(pd.to_numeric, errors="coerce")

                    if "^VIX" in cross_close.columns:
                        vix_series = cross_close["^VIX"].dropna()
                        if len(vix_series) >= 5:
                            vix_now = float(vix_series.iloc[-1])
                            vix_5d_ago = float(vix_series.iloc[-5])
                            macro_overlay["vix_level"] = vix_now
                            macro_overlay["vix_momentum_5d"] = vix_now - vix_5d_ago
                            logger.info(
                                "Cross-asset: VIX=%.1f momentum_5d=%.1f",
                                vix_now, vix_now - vix_5d_ago,
                            )

                    if "^TNX" in cross_close.columns and "^TYX" in cross_close.columns:
                        tnx = cross_close["^TNX"].dropna()
                        tyx = cross_close["^TYX"].dropna()
                        if len(tnx) > 0 and len(tyx) > 0:
                            slope = float(tnx.iloc[-1]) - float(tyx.iloc[-1])
                            macro_overlay["yield_curve_slope"] = slope
                            logger.info("Cross-asset: yield curve slope=%.3f", slope)
            except Exception as e:
                logger.debug("Cross-asset signalen fout: %s", e)

            # ── Macro data ─────────────────────────────────────────────
            try:
                macro_snap = macro_provider.get_macro_snapshot()
                if macro_snap:
                    # Merge cross-asset overlay into macro snapshot
                    macro_snap.update(macro_overlay)
                    await bus.publish(topics.MACRO_UPDATED, {
                        "sender_agent_id": "data_pipeline",
                        "overlay":         macro_snap,
                    })
                elif macro_overlay:
                    await bus.publish(topics.MACRO_UPDATED, {
                        "sender_agent_id": "data_pipeline",
                        "overlay":         macro_overlay,
                    })
            except Exception as e:
                logger.debug("Macro data fout: %s", e)

        except Exception as e:
            logger.error("Data pipeline fout: %s", e, exc_info=True)

        await asyncio.sleep(300)  # elke 5 minuten


async def main() -> None:
    logger.info("=" * 60)
    logger.info("%s starting", settings.fund_name)
    logger.info("Universe: %d tickers | Benchmark: %s", len(settings.universe), settings.benchmark)
    logger.info("Paper trading: %s", settings.paper_trading)
    logger.info("=" * 60)

    bus = MessageBus()
    await bus.start()

    agents, price_receivers, broker = await build_agents(bus)

    # Graceful shutdown
    loop = asyncio.get_event_loop()
    shutdown_event = asyncio.Event()

    def _shutdown_handler():
        logger.info("Shutdown signal received")
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _shutdown_handler)
        except NotImplementedError:
            pass  # Windows

    # Start scheduler
    from scheduler.jobs import build_scheduler
    scheduler = build_scheduler(bus)
    scheduler.start()
    logger.info("Scheduler started: 6 market-calendar jobs active")

    # Start all agents as tasks
    agent_tasks = [asyncio.create_task(agent.start(), name=agent.agent_id) for agent in agents]

    # Start data pipeline — geeft prijzen aan alle agents
    pipeline_task = asyncio.create_task(run_data_pipeline(bus, price_receivers, broker), name="data_pipeline")

    logger.info("All %d agents started", len(agents))

    # Wait for shutdown
    await shutdown_event.wait()

    logger.info("Shutting down agents...")
    scheduler.shutdown(wait=False)
    for agent in agents:
        agent.stop()

    pipeline_task.cancel()

    await asyncio.gather(*agent_tasks, return_exceptions=True)
    await bus.stop()

    logger.info("%s shutdown complete", settings.fund_name)


if __name__ == "__main__":
    asyncio.run(main())
