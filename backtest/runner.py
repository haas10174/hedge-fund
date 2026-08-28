"""
Backtest runner — CLI entry point + walk-forward support.

Gebruik:
  python backtest/runner.py                                  # standaard backtest
  python backtest/runner.py --start 2005-01-01 --end 2025-01-01
  python backtest/runner.py --two-decades                    # 20 jaar, volledig universum
  python backtest/runner.py --two-decades --compare-sessions # met vs. zonder Azië-overlay
  python backtest/runner.py --walk-forward                   # walk-forward validatie
  python backtest/runner.py --no-sessions                    # overlay uitschakelen

Data komt uit data/providers/market_history.py: eerst de lokale cache, dan
Stooq, dan yfinance. Eenmaal gedownload draait een run volledig offline.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Root toevoegen aan path
sys.path.insert(0, str(Path(__file__).parent.parent))


def run_single(
    tickers: list[str],
    start: str,
    end: str,
    initial_capital: float = 100_000.0,
    warmup_bars: int = 252,
    verbose: bool = True,
    use_sessions: bool = True,
    benchmark: str = "SPY",
    sources: tuple[str, ...] = ("cache", "stooq", "yfinance"),
    return_engine: bool = False,
    progress_path: str | None = None,
    rebalance_threshold: float | None = None,
):
    """Eén backtest over het gevraagde venster. De warmup wordt vóór `start`
    opgehaald, zodat de volledige gevraagde periode ook echt geëvalueerd wordt."""
    from backtest.data_feed import HistoricalDataFeed
    from backtest.engine import BacktestEngine, BacktestConfig

    feed = HistoricalDataFeed.from_provider(
        tickers=tickers,
        start=start,
        end=end,
        warmup_bars=warmup_bars,
        benchmark=benchmark,
        sources=sources,
    )

    config = BacktestConfig(
        initial_capital=initial_capital,
        benchmark_ticker=benchmark,
        use_global_sessions=use_sessions,
        session_sources=sources,
        progress_path=progress_path,
        **({"rebalance_threshold": rebalance_threshold}
           if rebalance_threshold is not None else {}),
    )
    engine = BacktestEngine(feed, config)
    report = engine.run(verbose=verbose)
    return (report, engine) if return_engine else report


def run_walk_forward(
    tickers: list[str],
    start: str,
    end: str,
    train_years: int = 2,
    test_months: int = 6,
    initial_capital: float = 100_000.0,
) -> list["PerformanceReport"]:
    """
    Walk-forward validatie:
    Train 2 jaar -> test 6 maanden -> schuif op -> herhaal.
    """
    from backtest.data_feed import HistoricalDataFeed
    from backtest.engine import BacktestEngine, BacktestConfig
    import numpy as np

    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    train_days = train_years * 252
    test_days = test_months * 21

    reports = []
    window_start = start_dt

    window_num = 0
    while True:
        train_end = window_start + timedelta(days=train_days * 7 // 5)  # calendar days
        test_end = train_end + timedelta(days=test_days * 7 // 5)

        if test_end > end_dt:
            break

        window_num += 1
        logger.info(
            "Walk-forward window %d: train=%s->%s test=%s->%s",
            window_num,
            window_start.date(), train_end.date(),
            train_end.date(), test_end.date(),
        )

        # Backtest op test periode (train = warmup)
        feed = HistoricalDataFeed.from_provider(
            tickers=tickers,
            start=train_end.strftime("%Y-%m-%d"),
            end=test_end.strftime("%Y-%m-%d"),
            warmup_bars=train_days,
        )

        config = BacktestConfig(initial_capital=initial_capital)
        engine = BacktestEngine(feed, config)
        report = engine.run(verbose=False)
        reports.append(report)

        logger.info(
            "  Window %d: Sharpe=%.3f | Return=%.1f%% | MaxDD=%.1f%%",
            window_num, report.sharpe,
            report.total_return * 100,
            report.max_drawdown * 100,
        )

        window_start = train_end  # schuif op

    # Aggregeer
    if reports:
        sharpes = [r.sharpe for r in reports]
        print(f"\n{'-' * 50}")
        print(f"WALK-FORWARD SUMMARY ({window_num} windows)")
        print(f"{'-' * 50}")
        print(f"  Avg Sharpe:        {np.mean(sharpes):.3f}")
        print(f"  Std Sharpe:        {np.std(sharpes):.3f}")
        print(f"  Min Sharpe:        {min(sharpes):.3f}")
        print(f"  Max Sharpe:        {max(sharpes):.3f}")
        print(f"  % Positive Sharpe: {sum(s > 0 for s in sharpes) / len(sharpes):.0%}")
        print(f"  Avg Return p.a.:   {np.mean([r.annualized_return for r in reports]):.1%}")
        print(f"  Avg Max Drawdown:  {np.mean([r.max_drawdown for r in reports]):.1%}")
        print(f"{'-' * 50}\n")

    return reports


def save_results(
    report: "PerformanceReport",
    output_path: str = "backtest_results.json",
    extra: dict | None = None,
) -> None:
    data = {
        "total_return": report.total_return,
        "annualized_return": report.annualized_return,
        "benchmark_total_return": report.benchmark_total_return,
        "benchmark_annualized": report.benchmark_annualized,
        "alpha": report.alpha,
        "beta": report.beta,
        "sharpe": report.sharpe,
        "sortino": report.sortino,
        "calmar": report.calmar,
        "information_ratio": report.information_ratio,
        "max_drawdown": report.max_drawdown,
        "max_drawdown_duration_days": report.max_drawdown_duration_days,
        "annualized_vol": report.annualized_vol,
        "var_95": report.var_95,
        "cvar_95": report.cvar_95,
        "win_rate": report.win_rate,
        "profit_factor": report.profit_factor,
        "total_trades": report.total_trades,
        "total_commission": report.total_commission,
        "total_tob": report.total_tob,
        "total_slippage": report.total_slippage,
        "cost_drag_annualized": report.cost_drag_annualized,
        "final_nav": report.final_nav,
        "start_date": report.start_date,
        "end_date": report.end_date,
        "trading_days": report.trading_days,
        "best_month": report.best_month,
        "worst_month": report.worst_month,
        "positive_months_pct": report.positive_months_pct,
        "monthly_returns": report.monthly_returns,
    }
    if extra:
        data.update(extra)
    data = {k: _clean(v) for k, v in data.items()}
    # Infinity is geen geldige JSON; laat het als null door in plaats van
    # een bestand te schrijven dat andere tools niet kunnen lezen.
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False, default=str)
    logger.info("Resultaten opgeslagen in %s", output_path)


def _clean(value):
    import math
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return None
    return value


def compare_sessions(
    tickers: list[str],
    start: str,
    end: str,
    initial_capital: float,
    warmup_bars: int,
    sources: tuple[str, ...],
    output_prefix: str = "backtest_results",
    progress_path: str | None = None,
) -> None:
    """
    Draait dezelfde strategie twee keer: met en zonder de Azië/Europa-overlay.
    Het verschil isoleert precies wat de sessie-features bijdragen.
    """
    results = {}
    for label, use_sessions in (("baseline", False), ("sessions", True)):
        print(f"\n{'=' * 60}\n  RUN: {label}\n{'=' * 60}")
        report, engine = run_single(
            tickers=tickers, start=start, end=end,
            initial_capital=initial_capital, warmup_bars=warmup_bars,
            use_sessions=use_sessions, sources=sources,
            verbose=True, return_engine=True, progress_path=progress_path,
        )
        results[label] = report
        save_results(report, f"{output_prefix}_{label}.json")

        curve = engine.equity_curve()
        if not curve.empty:
            path = f"{output_prefix}_{label}_equity_curve.csv"
            curve.to_csv(path)
            logger.info("Verloop (%d dagen) opgeslagen in %s", len(curve), path)

    b, s_ = results["baseline"], results["sessions"]
    rows = [
        ("Totaal rendement", b.total_return, s_.total_return, "pct"),
        ("Rendement p.j.", b.annualized_return, s_.annualized_return, "pct"),
        ("Volatiliteit p.j.", b.annualized_vol, s_.annualized_vol, "pct"),
        ("Sharpe", b.sharpe, s_.sharpe, "num"),
        ("Sortino", b.sortino, s_.sortino, "num"),
        ("Calmar", b.calmar, s_.calmar, "num"),
        ("Max drawdown", b.max_drawdown, s_.max_drawdown, "pct"),
        ("Alpha p.j.", b.alpha, s_.alpha, "pct"),
        ("Beta", b.beta, s_.beta, "num"),
        ("Aantal trades", b.total_trades, s_.total_trades, "int"),
        ("Kostendrag p.j.", b.cost_drag_annualized, s_.cost_drag_annualized, "pct"),
    ]
    print(f"\n{'=' * 60}")
    print("  EFFECT VAN DE AZIE/EUROPA SESSIE-OVERLAY")
    print(f"{'=' * 60}")
    print(f"  {'Metriek':<20} {'zonder':>12} {'met':>12} {'delta':>12}")
    print(f"  {'-' * 58}")
    for name, bv, sv, kind in rows:
        if kind == "pct":
            print(f"  {name:<20} {bv:>11.2%} {sv:>11.2%} {sv - bv:>+11.2%}")
        elif kind == "int":
            print(f"  {name:<20} {bv:>12,} {sv:>12,} {sv - bv:>+12,}")
        else:
            print(f"  {name:<20} {bv:>12.3f} {sv:>12.3f} {sv - bv:>+12.3f}")
    print(f"{'=' * 60}\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="AlphaEngine Hedge Fund Backtest")
    parser.add_argument("--start", default="2018-01-01", help="Start datum (YYYY-MM-DD)")
    parser.add_argument("--end", default=date.today().isoformat(), help="Eind datum")
    parser.add_argument("--two-decades", action="store_true",
                        help="Twee decennia (start - 20 jaar t/m vandaag), volledig universum")
    parser.add_argument("--capital", type=float, default=100_000, help="Startkapitaal")
    parser.add_argument("--warmup", type=int, default=252,
                        help="Warmup bars, opgehaald vóór de startdatum")
    parser.add_argument("--walk-forward", action="store_true", help="Walk-forward validatie")
    parser.add_argument("--train-years", type=int, default=2, help="Train window in jaren (WF)")
    parser.add_argument("--test-months", type=int, default=6, help="Test window in maanden (WF)")
    parser.add_argument("--no-sessions", action="store_true",
                        help="Azie/Europa sessie-overlay uitschakelen")
    parser.add_argument("--compare-sessions", action="store_true",
                        help="Twee runs: met en zonder sessie-overlay")
    parser.add_argument("--rebalance-threshold", type=float, default=None,
                        help="Minimale gewichtsafwijking voor een rebalance "
                             "(default 0.02). Hoger = minder turnover en minder TOB.")
    parser.add_argument("--benchmark", default="SPY", help="Benchmark ticker")
    parser.add_argument("--sources", default="cache,stooq,yfinance",
                        help="Databronnen op volgorde")
    parser.add_argument("--output", default="backtest_results.json", help="Output bestand")
    parser.add_argument("--progress", default="backtest_progress.json",
                        help="Pad waar de voortgang wordt weggeschreven (dashboard leest dit)")
    parser.add_argument("--tickers", default=None,
                        help="Komma-gescheiden tickers (default: settings.universe)")
    parser.add_argument("--max-tickers", type=int, default=None,
                        help="Universum afkappen (default: alles)")
    args = parser.parse_args()

    from config.settings import settings

    start, end = args.start, args.end
    if args.two_decades:
        end = args.end if args.end != date.today().isoformat() else date.today().isoformat()
        start = (pd.Timestamp(end) - pd.DateOffset(years=20)).strftime("%Y-%m-%d")

    tickers = args.tickers.split(",") if args.tickers else list(settings.universe)
    if args.max_tickers:
        tickers = tickers[: args.max_tickers]

    sources = tuple(x.strip() for x in args.sources.split(",") if x.strip())

    print(f"\nAlphaEngine Backtest")
    print(f"Universe:  {len(tickers)} tickers | {start} -> {end}")
    print(f"Capital:   ${args.capital:,.0f}")
    print(f"Bronnen:   {' -> '.join(sources)}")
    print(f"Sessies:   {'uit' if args.no_sessions else 'Azie + Europa overlay aan'}\n")

    if args.compare_sessions:
        compare_sessions(
            tickers=tickers, start=start, end=end,
            initial_capital=args.capital, warmup_bars=args.warmup,
            sources=sources, output_prefix=args.output.replace(".json", ""),
            progress_path=args.progress,
        )
        return

    if args.walk_forward:
        reports = run_walk_forward(
            tickers=tickers,
            start=start,
            end=end,
            train_years=args.train_years,
            test_months=args.test_months,
            initial_capital=args.capital,
        )
        if reports:
            save_results(reports[-1], args.output)
        return

    report, engine = run_single(
        tickers=tickers,
        start=start,
        end=end,
        initial_capital=args.capital,
        warmup_bars=args.warmup,
        use_sessions=not args.no_sessions,
        benchmark=args.benchmark,
        sources=sources,
        return_engine=True,
        progress_path=args.progress,
        rebalance_threshold=args.rebalance_threshold,
    )
    save_results(report, args.output, extra={
        "universe_size": len(tickers),
        "sessions_enabled": not args.no_sessions,
        "rebalance_threshold": args.rebalance_threshold,
    })

    curve = engine.equity_curve()
    if not curve.empty:
        path = args.output.replace(".json", "_equity_curve.csv")
        curve.to_csv(path)
        logger.info("Verloop (%d dagen) opgeslagen in %s", len(curve), path)


if __name__ == "__main__":
    main()
