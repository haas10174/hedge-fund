"""
Historische OHLCV loader met meerdere bronnen en lokale cache.

Waarom deze laag bestaat:
  Voor een backtest over twee decennia is één datavendor te fragiel. Yahoo
  rate-limit, Stooq mist af en toe een index, en sommige netwerken blokkeren
  beide. Deze module probeert bronnen op volgorde en schrijft alles naar een
  CSV-cache, zodat een volgende run geen netwerk meer nodig heeft.

Bronvolgorde (instelbaar):
  1. cache      — data/cache/ohlcv/<symbol>.csv
  2. stooq      — gratis CSV, geen API key, ~30 jaar historie
  3. yfinance   — fallback

Canonieke symbolen zijn Yahoo-stijl ("^N225", "AAPL"); per bron wordt
vertaald naar het formaat van die vendor.
"""
from __future__ import annotations

import io
import logging
import os
import time
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path(
    os.environ.get(
        "HEDGEFUND_CACHE_DIR",
        Path(__file__).resolve().parents[2] / "data" / "cache" / "ohlcv",
    )
)
COLUMNS = ["open", "high", "low", "close", "volume"]

# Canoniek (Yahoo-stijl) -> Stooq ticker. Stooq gebruikt eigen index-codes.
_STOOQ_INDEX_MAP = {
    # Azië
    "^N225": "^nkx",      # Nikkei 225
    "^HSI": "^hsi",       # Hang Seng
    "000001.SS": "^shc",  # Shanghai Composite
    "^KS11": "^kospi",    # KOSPI
    "^AXJO": "^axjo",     # ASX 200
    "^TWII": "^twse",     # Taiwan Weighted
    "^BSESN": "^snx",     # Sensex
    "^STI": "^sti",       # Straits Times
    # Europa
    "^GDAXI": "^dax",
    "^FTSE": "^ukx",
    "^FCHI": "^cac",
    "^STOXX50E": "^stx50",
    "^AEX": "^aex",
    # VS
    "^GSPC": "^spx",
    "^NDX": "^ndx",
    "^DJI": "^dji",
    "^VIX": "^vix",
}


def _to_stooq(symbol: str) -> str:
    if symbol in _STOOQ_INDEX_MAP:
        return _STOOQ_INDEX_MAP[symbol]
    if symbol.startswith("^") or "." in symbol:
        return symbol.lower()
    return f"{symbol.lower()}.us"


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Kolomnamen naar lowercase, datum-index, gesorteerd, zonder duplicaten."""
    df = df.rename(columns={c: str(c).strip().lower() for c in df.columns})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["close"])


# ─── Bronnen ──────────────────────────────────────────────────────


def _fetch_stooq(symbol: str, start: str, end: str, timeout: int = 30) -> pd.DataFrame | None:
    import requests

    url = "https://stooq.com/q/d/l/"
    params = {
        "s": _to_stooq(symbol),
        "i": "d",
        "d1": pd.Timestamp(start).strftime("%Y%m%d"),
        "d2": pd.Timestamp(end).strftime("%Y%m%d"),
    }
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    text = resp.text.strip()
    # Stooq antwoordt met platte tekst bij een onbekend of gelimiteerd symbool
    if not text or not text.lower().startswith("date"):
        logger.debug("Stooq gaf geen data voor %s: %r", symbol, text[:80])
        return None
    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        return None
    return _normalize(df)


def _fetch_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    import yfinance as yf

    raw = yf.download(
        symbol, start=start, end=end,
        auto_adjust=True, progress=False, threads=False,
    )
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _normalize(raw)


_FETCHERS = {"stooq": _fetch_stooq, "yfinance": _fetch_yfinance}


# ─── Cache ────────────────────────────────────────────────────────


def _cache_path(symbol: str, cache_dir: Path) -> Path:
    safe = symbol.replace("^", "_idx_").replace("/", "_").replace(".", "_")
    return cache_dir / f"{safe}.csv"


def _read_cache(symbol: str, cache_dir: Path) -> pd.DataFrame | None:
    path = _cache_path(symbol, cache_dir)
    if not path.exists():
        return None
    try:
        return _normalize(pd.read_csv(path))
    except Exception as e:  # corrupte cache mag een run niet breken
        logger.warning("Cache onleesbaar voor %s (%s) — wordt genegeerd", symbol, e)
        return None


def _write_cache(symbol: str, df: pd.DataFrame, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(symbol, cache_dir)
    existing = _read_cache(symbol, cache_dir)
    if existing is not None and not existing.empty:
        df = pd.concat([existing, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(path, index_label="date")


def _covers(df: pd.DataFrame | None, start: str, end: str, tolerance_days: int = 7) -> bool:
    """Dekt de cache het gevraagde venster (met marge voor feestdagen)?"""
    if df is None or df.empty:
        return False
    want_start = pd.Timestamp(start)
    want_end = pd.Timestamp(end)
    tol = pd.Timedelta(days=tolerance_days)
    return df.index[0] <= want_start + tol and df.index[-1] >= want_end - tol


# ─── Publieke API ─────────────────────────────────────────────────


def load_symbol(
    symbol: str,
    start: str,
    end: str,
    sources: tuple[str, ...] = ("cache", "stooq", "yfinance"),
    cache_dir: Path = CACHE_DIR,
    retries: int = 2,
) -> pd.DataFrame | None:
    """OHLCV voor één symbool. None als geen enkele bron levert."""
    cached = _read_cache(symbol, cache_dir) if "cache" in sources else None
    if _covers(cached, start, end):
        return cached.loc[start:end]

    for name in sources:
        if name == "cache":
            continue
        fetcher = _FETCHERS.get(name)
        if fetcher is None:
            continue
        for attempt in range(retries):
            try:
                df = fetcher(symbol, start, end)
                if df is not None and not df.empty:
                    _write_cache(symbol, df, cache_dir)
                    logger.debug("%s via %s: %d bars", symbol, name, len(df))
                    return df.loc[start:end]
                break  # bron kent het symbool niet — volgende bron
            except Exception as e:
                if attempt == retries - 1:
                    logger.debug("%s via %s mislukt: %s", symbol, name, e)
                else:
                    time.sleep(1.5 * (attempt + 1))

    # Onvolledige cache is beter dan niets
    if cached is not None and not cached.empty:
        logger.warning("%s: alleen onvolledige cache beschikbaar (%s → %s)",
                       symbol, cached.index[0].date(), cached.index[-1].date())
        return cached.loc[start:end]
    return None


def load_panel(
    symbols: list[str],
    start: str,
    end: str,
    sources: tuple[str, ...] = ("cache", "stooq", "yfinance"),
    cache_dir: Path = CACHE_DIR,
    min_bars: int = 100,
) -> dict[str, pd.DataFrame]:
    """
    Laadt meerdere symbolen en geeft een dict veld -> DataFrame
    (index = datum, kolommen = symbolen) voor open/high/low/close/volume.
    Symbolen zonder bruikbare data worden overgeslagen.
    """
    frames: dict[str, pd.DataFrame] = {}
    missing: list[str] = []

    for sym in symbols:
        df = load_symbol(sym, start, end, sources=sources, cache_dir=cache_dir)
        if df is None or len(df) < min_bars:
            missing.append(sym)
            continue
        frames[sym] = df

    if missing:
        logger.warning("Geen (voldoende) data voor %d symbolen: %s",
                       len(missing), ", ".join(missing[:15]))
    if not frames:
        raise RuntimeError(
            "Geen enkel symbool kon geladen worden. Controleer netwerktoegang tot "
            "stooq.com / Yahoo Finance, of vul data/cache/ohlcv/ met CSV-bestanden "
            "(kolommen: date,open,high,low,close,volume)."
        )

    panel: dict[str, pd.DataFrame] = {}
    for field in COLUMNS:
        panel[field] = pd.DataFrame({sym: f[field] for sym, f in frames.items()}).sort_index()
    return panel


def cache_status(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Overzicht van wat er lokaal beschikbaar is — handig bij offline runs."""
    rows = []
    for path in sorted(cache_dir.glob("*.csv")):
        try:
            df = _normalize(pd.read_csv(path))
            rows.append({
                "file": path.name, "bars": len(df),
                "start": df.index[0].date(), "end": df.index[-1].date(),
            })
        except Exception:
            rows.append({"file": path.name, "bars": 0, "start": None, "end": None})
    return pd.DataFrame(rows)
