"""
Synthetische marktdata voor het testen van de backtest-pipeline.

LET OP: dit is GEEN echte marktdata. Prijzen komen uit een random-walk met
een gemeenschappelijke marktfactor en volatiliteitsregimes. Gebruik dit
uitsluitend om te controleren of de pipeline werkt (loader → sessie-features →
engine → metrics), nooit om iets over de strategie te concluderen.

Gebruik:
    python scripts/synthetic_market_data.py --out /tmp/cache --years 20
    HEDGEFUND_CACHE_DIR=/tmp/cache python backtest/runner.py \\
        --start 2005-01-01 --sources cache
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _sessions(start: str, end: str, closed_prob: float, rng: np.random.Generator) -> pd.DatetimeIndex:
    """Handelsdagen: weekdagen minus wat feestdagen, per beurs verschillend."""
    days = pd.bdate_range(start, end)
    keep = rng.random(len(days)) > closed_prob
    return days[keep]


def _ohlc_from_returns(
    dates: pd.DatetimeIndex,
    rets: np.ndarray,
    intraday_vol: np.ndarray,
    start_price: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Bouwt een consistente OHLC-bar rond elke close: low <= open,close <= high."""
    close = start_price * np.exp(np.cumsum(rets))
    prev_close = np.concatenate([[start_price], close[:-1]])

    gap = rng.normal(0, intraday_vol * 0.3)
    open_ = prev_close * (1 + gap)

    # Range rond het pad van de dag, altijd omsluitend.
    body_hi = np.maximum(open_, close)
    body_lo = np.minimum(open_, close)
    high = body_hi * (1 + np.abs(rng.normal(0, intraday_vol * 0.6)))
    low = body_lo * (1 - np.abs(rng.normal(0, intraday_vol * 0.6)))

    volume = rng.lognormal(mean=15, sigma=0.4, size=len(dates)).round()

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def generate(
    out_dir: Path,
    us_tickers: list[str],
    asia_indices: list[str],
    europe_indices: list[str],
    benchmark: str = "SPY",
    start: str = "2004-01-01",
    end: str = "2025-08-01",
    seed: int = 7,
) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = pd.bdate_range(start, end)
    n = len(master)

    # Volatiliteitsregime als tweetoestands-Markovketen: rustige markten met
    # af en toe een langere stressperiode, zoals 2008 en 2020.
    regime = np.zeros(n, dtype=int)
    for i in range(1, n):
        p_switch = 0.004 if regime[i - 1] == 0 else 0.02
        regime[i] = 1 - regime[i - 1] if rng.random() < p_switch else regime[i - 1]
    vol = np.where(regime == 1, 0.028, 0.009)
    drift = np.where(regime == 1, -0.0006, 0.0004)

    # Gemeenschappelijke wereldwijde factor: hierdoor bewegen Azië, Europa en
    # de VS samen, wat de sessie-features iets geeft om op te reageren.
    global_factor = rng.normal(drift, vol)
    market = pd.Series(global_factor, index=master)

    def write(symbol: str, df: pd.DataFrame) -> None:
        safe = symbol.replace("^", "_idx_").replace("/", "_").replace(".", "_")
        df.to_csv(out_dir / f"{safe}.csv", index_label="date")

    # ─── Amerikaanse aandelen ─────────────────────────────────────
    for i, ticker in enumerate(us_tickers + [benchmark]):
        dates = _sessions(start, end, 0.012, rng)
        m = market.reindex(dates).fillna(0).values
        beta = 1.0 if ticker == benchmark else rng.uniform(0.6, 1.5)
        idio_vol = 0.0 if ticker == benchmark else rng.uniform(0.008, 0.018)
        rets = beta * m + rng.normal(0, idio_vol, len(dates))
        iv = np.abs(m) + idio_vol
        write(ticker, _ohlc_from_returns(dates, rets, iv, rng.uniform(20, 120), rng))

    # ─── Aziatische indices ───────────────────────────────────────
    # Zelfde kalenderdag, andere klok: deze sessies sluiten voordat de VS opent.
    for sym in asia_indices:
        dates = _sessions(start, end, 0.05, rng)     # meer feestdagen
        m = market.reindex(dates).fillna(0).values
        beta = rng.uniform(0.5, 1.1)
        rets = beta * m + rng.normal(0, 0.010, len(dates))
        iv = np.abs(m) + 0.010
        write(sym, _ohlc_from_returns(dates, rets, iv, rng.uniform(1500, 30000), rng))

    # ─── Europese indices ─────────────────────────────────────────
    for sym in europe_indices:
        dates = _sessions(start, end, 0.03, rng)
        m = market.reindex(dates).fillna(0).values
        beta = rng.uniform(0.7, 1.2)
        rets = beta * m + rng.normal(0, 0.009, len(dates))
        iv = np.abs(m) + 0.009
        write(sym, _ohlc_from_returns(dates, rets, iv, rng.uniform(3000, 15000), rng))

    n_files = len(list(out_dir.glob("*.csv")))
    print(f"{n_files} synthetische CSV-bestanden geschreven naar {out_dir}")
    print(f"Periode: {master[0].date()} tot {master[-1].date()} ({n} bars)")
    print(f"Stressregime actief op {100 * regime.mean():.1f}% van de dagen")


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from backtest.global_sessions import ASIA_INDICES, EUROPE_INDICES
    from config.settings import settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Doelmap voor de CSV-cache")
    parser.add_argument("--start", default="2004-01-01")
    parser.add_argument("--end", default="2025-08-01")
    parser.add_argument("--tickers", type=int, default=40, help="Aantal US tickers")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    generate(
        out_dir=Path(args.out),
        us_tickers=list(settings.universe)[: args.tickers],
        asia_indices=ASIA_INDICES,
        europe_indices=EUROPE_INDICES,
        start=args.start,
        end=args.end,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
