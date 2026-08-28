"""
Historical data feed — replays OHLCV bar by bar.
Simulates market data flow voor het backtest event loop.

Elke bar bevat: date, OHLCV per ticker, volume, features.
De engine consumeert bars sequentieel — geen lookahead bias mogelijk.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Bar:
    """Één tijdstap in de backtest."""
    date: pd.Timestamp
    open: pd.Series     # ticker -> open price
    high: pd.Series
    low: pd.Series
    close: pd.Series
    volume: pd.Series
    bar_index: int
    is_last: bool = False


@dataclass
class DataFeedConfig:
    start: str
    end: str
    warmup_bars: int = 252          # bars voor het backtest window (niet geëvalueerd)
    interval: str = "1d"


class HistoricalDataFeed:
    """
    Laadt historische OHLCV data en replays bar-for-bar.
    Geen lookahead bias: agents ontvangen alleen data t/m huidige bar.
    """

    def __init__(
        self,
        prices: pd.DataFrame,           # adj close, tickers als kolommen
        opens: pd.DataFrame | None = None,
        highs: pd.DataFrame | None = None,
        lows: pd.DataFrame | None = None,
        volumes: pd.DataFrame | None = None,
        config: DataFeedConfig | None = None,
        benchmark: pd.Series | None = None,
    ) -> None:
        self._prices = prices.sort_index()
        self._opens = opens.sort_index() if opens is not None else prices.sort_index()
        self._highs = highs.sort_index() if highs is not None else prices.sort_index()
        self._lows = lows.sort_index() if lows is not None else prices.sort_index()
        self._volumes = volumes.sort_index() if volumes is not None else pd.DataFrame(
            np.ones_like(prices.values) * 1_000_000,
            index=prices.index,
            columns=prices.columns,
        )
        self.config = config or DataFeedConfig(
            start=str(prices.index[0].date()),
            end=str(prices.index[-1].date()),
        )
        self._tickers = prices.columns.tolist()
        self._current_idx: int = 0
        # Log returns één keer vooraf; per bar wordt er alleen nog geslicet.
        # Voorheen werd dit voor élke bar over de volledige historie herrekend,
        # wat de looptijd kwadratisch in het aantal bars maakte.
        self._log_returns = np.log(self._prices / self._prices.shift(1)).iloc[1:]
        # Benchmark staat buiten het handelsuniversum: hij mag de metrics
        # voeden zonder dat de optimizer erin kan alloceren.
        self.benchmark = (
            benchmark.reindex(self._prices.index).ffill()
            if benchmark is not None else None
        )

    @property
    def tickers(self) -> list[str]:
        return self._tickers

    @property
    def trading_days(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self._prices.index)

    @property
    def eval_start_date(self) -> pd.Timestamp:
        """Eerste datum na de warmup — vanaf hier telt de performance."""
        idx = min(self.config.warmup_bars, len(self._prices) - 1)
        return pd.Timestamp(self._prices.index[idx])

    @property
    def total_bars(self) -> int:
        return len(self._prices)

    @property
    def eval_bars(self) -> int:
        return max(0, len(self._prices) - self.config.warmup_bars)

    def prices_up_to(self, idx: int, window: int | None = None) -> pd.DataFrame:
        """
        Prijzen t/m bar idx — geen lookahead.
        `window` beperkt tot de laatste n bars: alle indicatoren kijken hooguit
        252 bars terug, dus de rest meeslepen kost alleen rekentijd.
        """
        end = idx + 1
        start = max(0, end - window) if window else 0
        return self._prices.iloc[start:end]

    def returns_up_to(self, idx: int, window: int | None = None) -> pd.DataFrame:
        """
        Log returns t/m bar idx, uit de voorberekende matrix.

        Rijen waarin álle tickers ontbreken vervallen; rijen waarin sommige
        tickers ontbreken blijven staan. Een gewone dropna() zou over twee
        decennia elke datum vóór de beursgang van de jongste ticker wissen.
        """
        end = idx      # _log_returns loopt één bar achter op _prices
        start = max(0, end - window) if window else 0
        return self._log_returns.iloc[start:end]

    def __iter__(self) -> Iterator[Bar]:
        n = len(self._prices)
        for i in range(n):
            row_date = self._prices.index[i]
            is_last = i == n - 1

            yield Bar(
                date=row_date,
                open=self._opens.iloc[i],
                high=self._highs.iloc[i],
                low=self._lows.iloc[i],
                close=self._prices.iloc[i],
                volume=self._volumes.iloc[i],
                bar_index=i,
                is_last=is_last,
            )

    def in_warmup(self, bar_index: int) -> bool:
        return bar_index < self.config.warmup_bars

    @classmethod
    def from_provider(
        cls,
        tickers: list[str],
        start: str,
        end: str,
        warmup_bars: int = 252,
        benchmark: str | None = "SPY",
        sources: tuple[str, ...] = ("cache", "stooq", "yfinance"),
    ) -> "HistoricalDataFeed":
        """
        Laadt het handelsuniversum via de multi-source provider (cache → Stooq →
        yfinance) plus, apart, de benchmark.

        De warmup wordt vóór `start` opgehaald in plaats van eruit geknipt: zo
        beslaat de geëvalueerde periode werkelijk het gevraagde venster, en
        verliest een 20-jaars run niet zijn eerste jaar aan het inlopen van de
        252-daags vensters.
        """
        from data.providers.market_history import load_panel

        # ~1,45 kalenderdag per handelsdag, plus marge.
        fetch_start = (
            pd.Timestamp(start) - pd.Timedelta(days=int(warmup_bars * 1.6) + 30)
        ).strftime("%Y-%m-%d")

        logger.info(
            "Laden: %d tickers, %s → %s (warmup vanaf %s)",
            len(tickers), start, end, fetch_start,
        )

        symbols = list(dict.fromkeys(tickers + ([benchmark] if benchmark else [])))
        panel = load_panel(symbols, fetch_start, end, sources=sources, min_bars=warmup_bars + 63)

        close = panel["close"]
        bench_series = close[benchmark].copy() if benchmark in close.columns else None
        if benchmark and bench_series is None:
            logger.warning("Benchmark %s niet beschikbaar — alpha/beta blijven leeg", benchmark)

        tradable = [t for t in close.columns if t != benchmark]
        close = close[tradable].dropna(how="all")

        # Vooruit vullen over lokale feestdagen; nooit achteruit, want dat zou
        # toekomstige informatie naar voren halen. Tickers die aan het begin
        # nog niet noteerden houden hun NaN's en worden dan overgeslagen.
        max_gap = 5
        close = close.ffill(limit=max_gap)

        # Bars vóór `start` vormen de warmup; het aantal is dus datagedreven.
        eval_mask = close.index >= pd.Timestamp(start)
        actual_warmup = int((~eval_mask).sum())
        if actual_warmup < warmup_bars:
            logger.warning(
                "Slechts %d warmup-bars beschikbaar vóór %s (gevraagd: %d)",
                actual_warmup, start, warmup_bars,
            )

        logger.info(
            "Geladen: %d tickers, %d bars (%d warmup + %d evaluatie), %s → %s",
            len(tradable), len(close), actual_warmup, int(eval_mask.sum()),
            close.index[0].date(), close.index[-1].date(),
        )

        def _aligned(field: str) -> pd.DataFrame:
            df = panel[field].reindex(index=close.index, columns=tradable).ffill(limit=max_gap)
            # Waar de bar zelf ontbreekt maar de close bekend is, is de meest
            # eerlijke aanname een vlakke bar op die close.
            return df.where(df.notna(), close)

        return cls(
            prices=close,
            opens=_aligned("open"),
            highs=_aligned("high"),
            lows=_aligned("low"),
            volumes=panel["volume"].reindex(index=close.index, columns=tradable).ffill(limit=max_gap),
            config=DataFeedConfig(start=start, end=end, warmup_bars=actual_warmup),
            benchmark=bench_series,
        )

    @classmethod
    def from_yfinance(
        cls,
        tickers: list[str],
        start: str,
        end: str,
        warmup_bars: int = 252,
    ) -> "HistoricalDataFeed":
        import yfinance as yf

        logger.info("Downloading data: %d tickers %s → %s", len(tickers), start, end)
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"].dropna(how="all", axis=1)
            open_ = raw["Open"].reindex(columns=close.columns)
            high = raw["High"].reindex(columns=close.columns)
            low = raw["Low"].reindex(columns=close.columns)
            volume = raw["Volume"].reindex(columns=close.columns)
        else:
            close = raw[["Close"]].rename(columns={"Close": tickers[0]})
            open_ = raw[["Open"]].rename(columns={"Open": tickers[0]})
            high = raw[["High"]].rename(columns={"High": tickers[0]})
            low = raw[["Low"]].rename(columns={"Low": tickers[0]})
            volume = raw[["Volume"]].rename(columns={"Volume": tickers[0]})

        # Drop tickers met te veel missende waarden
        min_obs = warmup_bars + 63
        close = close.dropna(thresh=min_obs, axis=1)
        available = close.columns.tolist()

        logger.info("Data loaded: %d tickers, %d bars", len(available), len(close))

        return cls(
            prices=close,
            opens=open_.reindex(columns=available),
            highs=high.reindex(columns=available),
            lows=low.reindex(columns=available),
            volumes=volume.reindex(columns=available),
            config=DataFeedConfig(start=start, end=end, warmup_bars=warmup_bars),
        )
