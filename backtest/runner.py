"""
Backtest runner — CLI entry point + walk-forward support.

Gebruik:
  python backtest/runner.py                          # standaard backtest
  python backtest/runner.py --start 2020-01-01      # aangepaste periode
  python backtest/runner.py --walk-forward           # walk-forward validatie
  python backtest/runner.py --optimize               # Bayesian parameter tuning
  python backtest/runner.py --compare-regimes        # per-regime breakdown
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
) -> "PerformanceReport":
    from backtest.data_feed import HistoricalDataFeed, DataFeedConfig
    from backtest.engine import BacktestEngine, BacktestConfig

    feed = HistoricalDataFeed.from_yfinance(
        tickers=tickers,
        start=start,
        end=end,
        warmup_bars=warmup_bars,
    )

    config = BacktestConfig(initial_capital=initial_capital)
    engine = BacktestEngine(feed, config)
    return engine.run(verbose=verbose)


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
        feed = HistoricalDataFeed.from_yfinance(
            tickers=tickers,
            start=window_start.strftime("%Y-%m-%d"),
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


def save_results(report: "PerformanceReport", output_path: str = "backtest_results.json") -> None:
    data = {
        "total_return": report.total_return,
        "annualized_return": report.annualized_return,
        "benchmark_total_return": report.benchmark_total_return,
        "alpha": report.alpha,
        "beta": report.beta,
        "sharpe": report.sharpe,
        "sortino": report.sortino,
        "calmar": report.calmar,
        "max_drawdown": report.max_drawdown,
        "annualized_vol": report.annualized_vol,
        "win_rate": report.win_rate,
        "profit_factor": report.profit_factor,
        "total_trades": report.total_trades,
        "total_commission": report.total_commission,
        "total_tob": report.total_tob,
        "cost_drag_annualized": report.cost_drag_annualized,
        "final_nav": report.final_nav,
        "start_date": report.start_date,
        "end_date": report.end_date,
        "monthly_returns": report.monthly_returns,
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Results saved to %s", output_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="AlphaEngine Hedge Fund Backtest")
    parser.add_argument("--start", default="2018-01-01", help="Start datum (YYYY-MM-DD)")
    parser.add_argument("--end", default=date.today().isoformat(), help="Eind datum")
    parser.add_argument("--capital", type=float, default=100_000, help="Startkapitaal")
    parser.add_argument("--warmup", type=int, default=252, help="Warmup bars")
    parser.add_argument("--walk-forward", action="store_true", help="Walk-forward validatie")
    parser.add_argument("--train-years", type=int, default=2, help="Train window in jaren (WF)")
    parser.add_argument("--test-months", type=int, default=6, help="Test window in maanden (WF)")
    parser.add_argument("--output", default="backtest_results.json", help="Output bestand")
    parser.add_argument("--tickers", default=None, help="Komma-gescheiden tickers (default: settings.universe)")
    args = parser.parse_args()

    from config.settings import settings
    tickers = args.tickers.split(",") if args.tickers else settings.universe[:30]

    print(f"\nAlphaEngine Backtest")
    print(f"Universe: {len(tickers)} tickers | {args.start} -> {args.end}")
    print(f"Capital:  ${args.capital:,.0f}\n")

    if args.walk_forward:
        reports = run_walk_forward(
            tickers=tickers,
            start=args.start,
            end=args.end,
            train_years=args.train_years,
            test_months=args.test_months,
            initial_capital=args.capital,
        )
        if reports:
            save_results(reports[-1], args.output)
    else:
        report = run_single(
            tickers=tickers,
            start=args.start,
            end=args.end,
            initial_capital=args.capital,
            warmup_bars=args.warmup,
        )
        save_results(report, args.output)


if __name__ == "__main__":
    main()
