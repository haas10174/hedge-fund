"""
Globale sessie-features: Azië en Europa als voorlopende indicator voor de VS.

Waarom dit werkt zonder lookahead
---------------------------------
De handelsdag loopt de klok rond. Op kalenderdag t (tijden in CET):

    Tokyo/Hongkong/Sydney sluiten   ~06:00 - 09:00
    Frankfurt/Londen/Parijs sluiten ~17:30
    New York opent                   15:30, sluit 22:00

De strategie berekent signalen op de Amerikaanse *close* van dag t en laat de
broker vullen op de *open* van dag t+1. Op dat beslismoment zijn de Aziatische
sessie van dag t (ruim 14 uur eerder gesloten) en de Europese sessie van dag t
(4,5 uur eerder gesloten) allebei volledig bekend. Beide mogen dus zonder lag
gebruikt worden — dat is precies de informatievoorsprong die deze module
exploiteert.

De koppeling gebeurt met een backward as-of join op de Amerikaanse
handelsdatum, niet met een gewone reindex. Als een Aziatische beurs gesloten
was (Golden Week, Chinees Nieuwjaar, Diwali) valt hij automatisch terug op de
laatst bekende sessie in plaats van een gat te laten vallen.

Alle normalisaties zijn rollend over een achterwaarts venster; er wordt nergens
over de volledige steekproef geschaald.

Features per index
------------------
    range_pos     (close - low) / (high - low)   0 = op de dag-low, 1 = op de high
    breakout      +1 als close > high[t-1], -1 als close < low[t-1], anders 0
    ret           close / close[t-1] - 1
    gap           open / close[t-1] - 1
    range_pct     (high - low) / close[t-1]      intraday-volatiliteit
    trend         close / MA20 - 1

Per regio worden die cross-sectioneel geaggregeerd (gemiddelde + breadth) en
samengevat in één `risk_on` score in [-1, 1].
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Indices die in 2005 al bestonden en een volledige twee decennia historie hebben.
ASIA_INDICES = ["^N225", "^HSI", "000001.SS", "^KS11", "^AXJO", "^TWII"]
EUROPE_INDICES = ["^GDAXI", "^FTSE", "^STOXX50E", "^FCHI", "^AEX"]

_FEATURES = ["range_pos", "breakout", "ret", "gap", "range_pct", "trend"]


def _index_features(ohlc: pd.DataFrame) -> pd.DataFrame:
    """Ruwe sessie-features voor één index uit zijn eigen daily OHLC."""
    o, h, l, c = ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"]
    prev_c, prev_h, prev_l = c.shift(1), h.shift(1), l.shift(1)

    rng = (h - l).replace(0, np.nan)
    out = pd.DataFrame(index=ohlc.index)

    # Waar in de eigen dagrange sloot de sessie? Dit is de "Asia high/low" kern:
    # een close tegen de high aan betekent dat kopers de sessie domineerden.
    out["range_pos"] = ((c - l) / rng).clip(0, 1)

    # Breakout door het high/low van de vorige sessie heen.
    out["breakout"] = np.select(
        [c > prev_h, c < prev_l],
        [1.0, -1.0],
        default=0.0,
    )

    out["ret"] = c / prev_c - 1
    out["gap"] = o / prev_c - 1
    out["range_pct"] = (h - l) / prev_c
    out["trend"] = c / c.rolling(20).mean() - 1

    return out


def _aggregate_region(
    panel: dict[str, pd.DataFrame],
    symbols: list[str],
    prefix: str,
) -> pd.DataFrame:
    """Middelt de features van alle indices in een regio en meet de breadth."""
    per_index: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        if sym not in panel:
            continue
        per_index[sym] = _index_features(panel[sym])

    if not per_index:
        logger.warning("Regio %s: geen enkele index beschikbaar", prefix)
        return pd.DataFrame()

    logger.info("Regio %s: %d indices (%s)", prefix, len(per_index), ", ".join(per_index))

    all_dates = sorted(set().union(*(df.index for df in per_index.values())))
    idx = pd.DatetimeIndex(all_dates)
    out = pd.DataFrame(index=idx)

    for feat in _FEATURES:
        stacked = pd.DataFrame(
            {sym: df[feat].reindex(idx) for sym, df in per_index.items()}
        )
        out[f"{prefix}_{feat}"] = stacked.mean(axis=1, skipna=True)

    # Breadth: aandeel van de regio dat in de bovenste helft van zijn dagrange sloot.
    range_pos = pd.DataFrame(
        {sym: df["range_pos"].reindex(idx) for sym, df in per_index.items()}
    )
    out[f"{prefix}_breadth"] = (range_pos > 0.5).sum(axis=1) / range_pos.notna().sum(axis=1)

    # Aandeel indices dat door het high van gisteren brak, minus het aandeel
    # dat door het low brak.
    brk = pd.DataFrame(
        {sym: df["breakout"].reindex(idx) for sym, df in per_index.items()}
    )
    out[f"{prefix}_breakout_breadth"] = (
        (brk > 0).sum(axis=1) - (brk < 0).sum(axis=1)
    ) / brk.notna().sum(axis=1).replace(0, np.nan)

    out[f"{prefix}_n_indices"] = range_pos.notna().sum(axis=1)
    return out


def _rolling_z(series: pd.Series, window: int = 252, clip: float = 3.0) -> pd.Series:
    """Z-score op een achterwaarts venster — nooit over de volledige steekproef."""
    mu = series.rolling(window, min_periods=60).mean()
    sd = series.rolling(window, min_periods=60).std()
    return ((series - mu) / sd.replace(0, np.nan)).clip(-clip, clip)


def build_session_features(
    start: str,
    end: str,
    asia: list[str] | None = None,
    europe: list[str] | None = None,
    sources: tuple[str, ...] = ("cache", "stooq", "yfinance"),
) -> pd.DataFrame:
    """
    Haalt de index-data op en bouwt de gecombineerde sessie-featuretabel.
    Index = kalenderdatum van de sessie (nog niet op US-handelsdagen gelegd).
    """
    from data.providers.market_history import load_panel

    asia = asia or ASIA_INDICES
    europe = europe or EUROPE_INDICES

    # Extra marge vooraan zodat rolling vensters (MA20, 252d z-score) al
    # ingelopen zijn op de eerste evaluatiedag.
    fetch_start = (pd.Timestamp(start) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")

    panel_raw = load_panel(asia + europe, fetch_start, end, sources=sources, min_bars=200)

    # load_panel geeft veld -> DataFrame; hier willen we symbool -> OHLC.
    by_symbol: dict[str, pd.DataFrame] = {}
    for sym in panel_raw["close"].columns:
        df = pd.DataFrame({f: panel_raw[f][sym] for f in ["open", "high", "low", "close"]})
        by_symbol[sym] = df.dropna(subset=["close"])

    frames = [
        _aggregate_region(by_symbol, asia, "asia"),
        _aggregate_region(by_symbol, europe, "europe"),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("Geen sessie-data beschikbaar voor Azië noch Europa")

    features = pd.concat(frames, axis=1).sort_index()

    # ─── Composiete risk-on score ─────────────────────────────────
    # Azië weegt zwaarder: het sluit het verst vóór de Amerikaanse open en
    # bevat dus de meeste nog niet verwerkte informatie.
    components: list[tuple[pd.Series, float]] = []

    def add(col: str, weight: float, transform=None) -> None:
        if col not in features.columns:
            return
        s = features[col]
        components.append(((transform(s) if transform else s), weight))

    # range_pos ligt in [0,1] -> hercentreren naar [-1,1]
    add("asia_range_pos", 0.30, lambda s: (s - 0.5) * 2)
    add("asia_breakout_breadth", 0.20)
    add("asia_trend", 0.15, lambda s: np.tanh(_rolling_z(s)))
    add("europe_range_pos", 0.15, lambda s: (s - 0.5) * 2)
    add("europe_breakout_breadth", 0.10)
    add("europe_trend", 0.10, lambda s: np.tanh(_rolling_z(s)))

    total_w = sum(w for _, w in components)
    raw = sum(s.fillna(0) * w for s, w in components) / max(total_w, 1e-9)

    # Volatiliteitsrem: een abnormaal brede Aziatische dagrange is stress,
    # ongeacht de richting van de close.
    vol_z = _rolling_z(features.get("asia_range_pct", pd.Series(dtype=float)))
    vol_penalty = np.tanh(vol_z.clip(lower=0) / 2).fillna(0) * 0.35

    features["risk_on"] = np.tanh(raw * 1.5) - vol_penalty
    features["risk_on"] = features["risk_on"].clip(-1, 1)
    features["asia_vol_z"] = vol_z

    return features


def align_to_trading_days(
    features: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    max_staleness_days: int = 5,
) -> pd.DataFrame:
    """
    Legt de sessie-features op de Amerikaanse handelskalender met een backward
    as-of join: handelsdag t krijgt de laatste sessie op of vóór t.

    Omdat de Aziatische en Europese sessies van dag t allebei sluiten voordat
    de VS op dag t+1 opent — het moment waarop orders gevuld worden — bevat dit
    geen lookahead. Data ouder dan `max_staleness_days` wordt weggegooid in
    plaats van eindeloos doorgetrokken.
    """
    if features.empty:
        return pd.DataFrame(index=trading_days)

    left = pd.DataFrame({"us_date": pd.DatetimeIndex(trading_days).tz_localize(None)})
    right = features.reset_index().rename(columns={features.index.name or "index": "session_date"})
    right["session_date"] = pd.to_datetime(right["session_date"])

    merged = pd.merge_asof(
        left.sort_values("us_date"),
        right.sort_values("session_date"),
        left_on="us_date",
        right_on="session_date",
        direction="backward",
        tolerance=pd.Timedelta(days=max_staleness_days),
    )

    merged = merged.set_index("us_date")
    merged.index.name = None
    staleness = (merged.index - merged["session_date"]).dt.days
    merged = merged.drop(columns=["session_date"])
    merged["session_staleness_days"] = staleness
    return merged


class SessionOverlay:
    """
    Vertaalt de risk-on score naar twee portefeuille-ingrepen:

      1. Bruto-exposure. Bij risk-off wordt een deel van de portefeuille naar
         cash geschoven; bij risk-on mag hij (tot een plafond) voller staan.
      2. Factor-tilt. Bij risk-off verschuift gewicht van momentum naar
         low-vol en quality — de defensieve factoren.

    De score wordt gladgestreken over enkele dagen: één zwakke Aziatische
    sessie is ruis, drie op rij is een signaal. Zonder die demping zou de
    overlay de turnover en daarmee de TOB-kosten opblazen.
    """

    def __init__(
        self,
        features: pd.DataFrame,
        smoothing_days: int = 3,
        base_gross: float = 1.0,
        min_gross: float = 0.35,
        max_gross: float = 1.0,
        sensitivity: float = 0.45,
        tilt_strength: float = 0.5,
        step: float = 0.10,
    ) -> None:
        self.step = step
        self.min_gross = min_gross
        self.max_gross = max_gross
        self.base_gross = base_gross
        self.sensitivity = sensitivity
        self.tilt_strength = tilt_strength

        if features.empty or "risk_on" not in features.columns:
            self._score = pd.Series(dtype=float)
        else:
            # Rolling mean kijkt uitsluitend achteruit.
            self._score = features["risk_on"].rolling(
                smoothing_days, min_periods=1
            ).mean()

        self._features = features

    @property
    def available(self) -> bool:
        return not self._score.empty

    def score_at(self, date: pd.Timestamp) -> float:
        if self._score.empty:
            return 0.0
        try:
            val = self._score.get(date, np.nan)
        except Exception:
            return 0.0
        return 0.0 if pd.isna(val) else float(val)

    def gross_exposure(self, date: pd.Timestamp) -> float:
        """
        Doel-bruto-exposure voor deze handelsdag, afgerond op vaste stappen.

        Zonder die afronding schuift de exposure elke dag een fractie op,
        raakt daarmee telkens de rebalance-drempel en herweegt de engine de
        hele portefeuille. In een run over twee decennia liep het aantal
        trades daardoor van ~380 naar ~3.400 en at het kostendrag (TOB!) het
        risicovoordeel op. Stappen van 10% laten de overlay alleen bewegen
        als het signaal wezenlijk verandert.
        """
        score = self.score_at(date)
        gross = self.base_gross * (1.0 + self.sensitivity * score)
        gross = float(np.clip(gross, self.min_gross, self.max_gross))
        if self.step and self.step > 0:
            gross = round(gross / self.step) * self.step
            gross = float(np.clip(gross, self.min_gross, self.max_gross))
        return gross

    def factor_tilt(self, date: pd.Timestamp) -> dict[str, float]:
        """
        Multiplicatieve aanpassing van de factorgewichten.
        Risk-off (< 0) versterkt low_vol/quality en dempt momentum.
        """
        score = self.score_at(date)
        k = self.tilt_strength * score
        return {
            "momentum": float(np.clip(1.0 + k, 0.2, 1.8)),
            "value": 1.0,
            "quality": float(np.clip(1.0 - k * 0.5, 0.4, 1.6)),
            "low_vol": float(np.clip(1.0 - k, 0.2, 1.8)),
        }

    def describe(self) -> str:
        if self._score.empty:
            return "SessionOverlay: geen data"
        s = self._score.dropna()
        return (
            f"SessionOverlay: {len(s)} dagen | "
            f"gem risk_on={s.mean():+.3f} | "
            f"risk-off dagen={100 * (s < -0.1).mean():.1f}% | "
            f"risk-on dagen={100 * (s > 0.1).mean():.1f}%"
        )
