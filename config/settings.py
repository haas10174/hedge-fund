from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── LLM ──────────────────────────────────────────────────────
    anthropic_api_key: str = ""
    llm_thinking_budget: int = 10000
    llm_max_daily_cost_usd: float = 10.0
    llm_cadence_minutes: int = 60

    # ─── Brokers ──────────────────────────────────────────────────
    alpaca_api_key: str = ""
    alpaca_api_secret: str = ""
    alpaca_base_url: str = "https://paper-api.alpaca.markets"
    ibkr_host: str = "127.0.0.1"
    ibkr_port: int = 7497
    ibkr_client_id: int = 1
    paper_trading: bool = True

    # ─── Data Providers ───────────────────────────────────────────
    # PRIMARY: Financial Modeling Prep (fundamentals, earnings, insider, economic)
    fmp_api_key: str = ""
    # MACRO: FRED
    fred_api_key: str = ""
    # NEWS
    news_api_key: str = ""
    # Congressional trading: Quiver Quantitative (optioneel, gratis account op quiverquant.com)
    quiver_token: str = ""
    # Price: IBKR primary (via broker), yfinance fallback (no key needed)

    # ─── Infrastructure ───────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite+aiosqlite:///./hedge_fund.db"
    messaging_backend: Literal["asyncio", "redis"] = "asyncio"
    log_level: str = "INFO"
    timezone: str = "Europe/Brussels"

    # ─── Fund Configuration ───────────────────────────────────────
    fund_name: str = "AlphaEngine Fund I"
    benchmark: str = "SPY"
    universe: list[str] = Field(default_factory=lambda: [
        # Tech (21)
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "AVGO", "CSCO", "ACN", "CRM", "ADBE", "INTC", "AMD", "QCOM",
        "TXN", "NOW", "INTU", "ANET", "ORCL", "IBM",
        # Financials (11)
        "JPM", "BAC", "V", "MA", "GS", "MS", "BLK", "SCHW", "AXP",
        "C", "USB",
        # Healthcare (16)
        "JNJ", "UNH", "LLY", "ABBV", "MRK", "TMO", "DHR", "ABT",
        "ISRG", "REGN", "VRTX", "BMY", "GILD", "MDT", "SYK", "ZTS",
        # Consumer Staples (8)
        "PG", "PEP", "KO", "COST", "WMT", "MCD", "MDLZ", "CL",
        # Consumer Discretionary (8)
        "HD", "NKE", "SBUX", "TGT", "LOW", "EL", "BKNG", "MAR",
        # Energy (7)
        "XOM", "CVX", "SLB", "EOG", "MPC", "PSX", "COP",
        # Industrials (10)
        "CAT", "DE", "GE", "HON", "UPS", "RTX", "LMT", "BA", "MMM", "FDX",
        # Materials (4)
        "LIN", "APD", "SHW", "FCX",
        # Utilities (4)
        "NEE", "DUK", "SO", "AEP",
        # REITs (4)
        "PLD", "AMT", "CCI", "EQIX",
        # Communication (7)
        "DIS", "NFLX", "CMCSA", "T", "VZ", "TMUS", "CHTR",
    ])

    # ─── Position Limits ──────────────────────────────────────────
    max_position_pct: float = 0.05
    max_sector_pct: float = 0.25
    max_gross_leverage: float = 1.0
    allow_short: bool = True          # short selling toestaan op negatieve alpha signalen
    min_trade_size_usd: float = 500.0

    # ─── Risk Parameters ──────────────────────────────────────────
    var_confidence: float = 0.975
    var_lookback_days: int = 252
    kelly_fraction: float = 0.25
    rebalance_threshold: float = 0.02

    # ─── Drawdown Controls ────────────────────────────────────────
    drawdown_alert_pct: float = 0.05
    drawdown_reduce_pct: float = 0.10
    drawdown_liquidate_pct: float = 0.20

    # ─── Belgian Tax ──────────────────────────────────────────────
    tob_rate: float = 0.0035  # 0.35% transaction tax (Taks op Beursverrichtingen)

    @field_validator("universe", mode="before")
    @classmethod
    def parse_universe(cls, v: str | list) -> list[str]:
        if isinstance(v, str):
            return [t.strip() for t in v.split(",") if t.strip()]
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
