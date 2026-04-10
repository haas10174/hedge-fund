"""SQLAlchemy ORM models — alle tabellen van het fund."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Integer, JSON, String, Text, UniqueConstraint, Index,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


# ─── Market Data ──────────────────────────────────────────────────

class OHLCVBar(Base):
    __tablename__ = "ohlcv_bars"
    __table_args__ = (
        UniqueConstraint("ticker", "date", "interval", name="uq_ohlcv"),
        Index("ix_ohlcv_ticker_date", "ticker", "date"),
    )
    id           = Column(Integer, primary_key=True, autoincrement=True)
    ticker       = Column(String(10), nullable=False)
    date         = Column(DateTime, nullable=False)
    interval     = Column(String(5), default="1d")
    open         = Column(Float)
    high         = Column(Float)
    low          = Column(Float)
    close        = Column(Float, nullable=False)
    adj_close    = Column(Float)
    volume       = Column(Float)
    source       = Column(String(20), default="yfinance")
    created_at   = Column(DateTime, default=datetime.utcnow)


class FundamentalSnapshot(Base):
    __tablename__ = "fundamental_snapshots"
    __table_args__ = (
        UniqueConstraint("ticker", "date", name="uq_fundamental"),
        Index("ix_fundamental_ticker", "ticker"),
    )
    id               = Column(Integer, primary_key=True, autoincrement=True)
    ticker           = Column(String(10), nullable=False)
    date             = Column(DateTime, nullable=False)
    pe_ratio         = Column(Float)
    pb_ratio         = Column(Float)
    ps_ratio         = Column(Float)
    roe              = Column(Float)
    roa              = Column(Float)
    roic             = Column(Float)
    gross_margin     = Column(Float)
    operating_margin = Column(Float)
    net_margin       = Column(Float)
    debt_to_equity   = Column(Float)
    current_ratio    = Column(Float)
    revenue_growth   = Column(Float)
    earnings_growth  = Column(Float)
    market_cap       = Column(Float)
    sector           = Column(String(50))
    beta             = Column(Float)
    piotroski_f      = Column(Integer)
    beneish_m        = Column(Float)
    created_at       = Column(DateTime, default=datetime.utcnow)


class MacroDataPoint(Base):
    __tablename__ = "macro_data"
    __table_args__ = (
        UniqueConstraint("series_id", "date", name="uq_macro"),
    )
    id        = Column(Integer, primary_key=True, autoincrement=True)
    series_id = Column(String(30), nullable=False)
    series_name = Column(String(100))
    date      = Column(DateTime, nullable=False)
    value     = Column(Float)
    z_score   = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)


# ─── Signals ──────────────────────────────────────────────────────

class Signal(Base):
    __tablename__ = "signals"
    __table_args__ = (
        Index("ix_signal_ticker_date", "ticker", "created_at"),
        Index("ix_signal_agent_type", "agent_id", "signal_type"),
    )
    id          = Column(Integer, primary_key=True, autoincrement=True)
    ticker      = Column(String(10), nullable=False)
    agent_id    = Column(String(50), nullable=False)
    signal_type = Column(String(30), nullable=False)
    value       = Column(Float, nullable=False)
    confidence  = Column(Float, default=0.5)
    rationale   = Column(Text)
    regime      = Column(String(30))
    metadata_   = Column("metadata", JSON)
    created_at  = Column(DateTime, default=datetime.utcnow, index=True)


# ─── Portfolio ────────────────────────────────────────────────────

class Position(Base):
    __tablename__ = "positions"
    __table_args__ = (
        Index("ix_position_ticker_date", "ticker", "as_of"),
    )
    id             = Column(Integer, primary_key=True, autoincrement=True)
    ticker         = Column(String(10), nullable=False)
    shares         = Column(Integer, default=0)
    avg_cost       = Column(Float)
    current_price  = Column(Float)
    market_value   = Column(Float)
    weight         = Column(Float)
    unrealized_pnl = Column(Float)
    realized_pnl   = Column(Float, default=0.0)
    as_of          = Column(DateTime, nullable=False)
    created_at     = Column(DateTime, default=datetime.utcnow)


class Trade(Base):
    __tablename__ = "trades"
    __table_args__ = (
        Index("ix_trade_ticker_date", "ticker", "executed_at"),
    )
    id              = Column(Integer, primary_key=True, autoincrement=True)
    ticker          = Column(String(10), nullable=False)
    side            = Column(String(4), nullable=False)  # buy | sell
    shares          = Column(Integer, nullable=False)
    price           = Column(Float, nullable=False)
    gross_value     = Column(Float)
    commission      = Column(Float, default=0.0)
    tob_tax         = Column(Float, default=0.0)        # Belgische TOB
    slippage        = Column(Float, default=0.0)
    net_value       = Column(Float)
    broker_order_id = Column(String(50))
    order_type      = Column(String(20), default="limit")
    executed_at     = Column(DateTime, nullable=False)
    created_at      = Column(DateTime, default=datetime.utcnow)


class NAVSnapshot(Base):
    __tablename__ = "nav_snapshots"
    date           = Column(DateTime, primary_key=True)
    nav            = Column(Float, nullable=False)
    cash           = Column(Float)
    equity         = Column(Float)
    total_return   = Column(Float)
    daily_return   = Column(Float)
    drawdown       = Column(Float)
    created_at     = Column(DateTime, default=datetime.utcnow)


# ─── Risk ─────────────────────────────────────────────────────────

class RiskSnapshot(Base):
    __tablename__ = "risk_snapshots"
    id                = Column(Integer, primary_key=True, autoincrement=True)
    date              = Column(DateTime, nullable=False, index=True)
    portfolio_var_95  = Column(Float)
    portfolio_var_975 = Column(Float)
    cvar_975          = Column(Float)
    current_drawdown  = Column(Float)
    max_drawdown      = Column(Float)
    concentration_hhi = Column(Float)
    sharpe_rolling    = Column(Float)
    garch_vol         = Column(Float)
    regime            = Column(String(30))
    limit_breaches    = Column(JSON)
    created_at        = Column(DateTime, default=datetime.utcnow)


# ─── Agent Logs ───────────────────────────────────────────────────

class AgentLog(Base):
    __tablename__ = "agent_logs"
    __table_args__ = (
        Index("ix_agentlog_agent_date", "agent_id", "created_at"),
    )
    id         = Column(Integer, primary_key=True, autoincrement=True)
    agent_id   = Column(String(50), nullable=False)
    action     = Column(String(100))
    reasoning  = Column(Text)
    inputs     = Column(JSON)
    outputs    = Column(JSON)
    llm_cost   = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)


# ─── Optimization ─────────────────────────────────────────────────

class OptimizationRun(Base):
    __tablename__ = "optimization_runs"
    id          = Column(Integer, primary_key=True, autoincrement=True)
    study_name  = Column(String(100), nullable=False)
    trial_id    = Column(Integer)
    params      = Column(JSON)
    score       = Column(Float)
    regime      = Column(String(30))
    created_at  = Column(DateTime, default=datetime.utcnow)


# ─── Earnings & Events ────────────────────────────────────────────

class EarningsEvent(Base):
    __tablename__ = "earnings_events"
    __table_args__ = (
        UniqueConstraint("ticker", "earnings_date", name="uq_earnings"),
    )
    id              = Column(Integer, primary_key=True, autoincrement=True)
    ticker          = Column(String(10), nullable=False)
    earnings_date   = Column(DateTime, nullable=False)
    estimated_eps   = Column(Float)
    actual_eps      = Column(Float)
    surprise_pct    = Column(Float)
    pre_action_taken = Column(Boolean, default=False)
    created_at      = Column(DateTime, default=datetime.utcnow)


# ─── Rebalancing Log ──────────────────────────────────────────────

class RebalanceLog(Base):
    __tablename__ = "rebalance_logs"
    id            = Column(Integer, primary_key=True, autoincrement=True)
    date          = Column(DateTime, nullable=False)
    regime        = Column(String(30))
    optimizer     = Column(String(20))
    n_trades      = Column(Integer)
    total_turnover = Column(Float)
    total_tob     = Column(Float)
    trigger       = Column(String(30))  # threshold | regime_change | scheduled | risk_breach
    created_at    = Column(DateTime, default=datetime.utcnow)
