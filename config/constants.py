from enum import Enum, auto


class Regime(str, Enum):
    BULL_TRENDING = "bull_trending"
    BEAR_TRENDING = "bear_trending"
    HIGH_VOL_MEAN_REVERT = "high_vol_mean_revert"
    LOW_VOL_RANGE = "low_vol_range"


class OptimizerMode(str, Enum):
    MVO = "mvo"                        # Mean-Variance Optimization (Markowitz)
    BLACK_LITTERMAN = "black_litterman"
    RISK_PARITY = "risk_parity"
    HRP = "hrp"                        # Hierarchical Risk Parity


class SignalType(str, Enum):
    FACTOR = "factor"
    TECHNICAL = "technical"
    SENTIMENT = "sentiment"
    FUNDAMENTAL = "fundamental"
    MACRO = "macro"
    ALPHA = "alpha"
    PAIRS = "pairs"
    INSIDER = "insider"
    CONGRESSIONAL = "congressional_trading"
    OPTIONS_FLOW = "options_flow"
    SHORT_INTEREST = "short_interest"
    EARNINGS_SURPRISE = "earnings_surprise"
    INSTITUTIONAL_FLOW = "institutional_flow"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    VWAP = "vwap"
    TWAP = "twap"


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class FundamentalTier(str, Enum):
    A = "A"  # High quality
    B = "B"  # Average
    C = "C"  # Low quality / avoid


class AgentStatus(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    IDLE = "idle"
    ERROR = "error"
    STOPPED = "stopped"


# Factor model names
FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom", "quality", "low_vol"]

# Regime to optimizer mapping
REGIME_OPTIMIZER: dict[str, str] = {
    Regime.BULL_TRENDING: OptimizerMode.BLACK_LITTERMAN,
    Regime.BEAR_TRENDING: OptimizerMode.RISK_PARITY,
    Regime.HIGH_VOL_MEAN_REVERT: OptimizerMode.HRP,
    Regime.LOW_VOL_RANGE: OptimizerMode.MVO,
}

# GICS Sector codes to names
SECTORS = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Healthcare",
    "XLE": "Energy",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLU": "Utilities",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
}

# FRED macro series
MACRO_SERIES = {
    "DGS10": "10Y Treasury Yield",
    "DGS2": "2Y Treasury Yield",
    "T10Y2Y": "10Y-2Y Yield Spread",
    "UNRATE": "Unemployment Rate",
    "CPIAUCSL": "CPI All Items",
    "VIXCLS": "VIX",
    "DTWEXBGS": "USD Trade-Weighted Index",
    "BAMLH0A0HYM2": "HY Credit Spread",
    "BAMLC0A0CM": "IG Credit Spread",
    "FEDFUNDS": "Fed Funds Rate",
    "T10YIE": "10Y Breakeven Inflation",
    "UMCSENT": "Consumer Sentiment",
}
