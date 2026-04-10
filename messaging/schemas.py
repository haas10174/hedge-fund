from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.utcnow()


def _uid() -> str:
    return str(uuid.uuid4())


class BaseMessage(BaseModel):
    topic: str
    sender_agent_id: str
    timestamp: datetime = Field(default_factory=_now)
    correlation_id: str = Field(default_factory=_uid)


# ─── Market Data ──────────────────────────────────────────────────

class DataUpdatedMessage(BaseMessage):
    topic: str = "DATA_UPDATED"
    tickers: list[str]
    data_type: str  # "ohlcv" | "fundamentals" | "macro" | "news"


# ─── Regime ───────────────────────────────────────────────────────

class RegimePayload(BaseModel):
    regime: str
    probabilities: dict[str, float]
    days_in_regime: int
    changed: bool


class RegimeDetectedMessage(BaseMessage):
    topic: str = "REGIME_DETECTED"
    payload: RegimePayload


# ─── Signals ──────────────────────────────────────────────────────

class SignalPayload(BaseModel):
    ticker: str
    signal_type: str
    value: float          # -1.0 to +1.0
    confidence: float     # 0.0 to 1.0
    rationale: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SignalsReadyMessage(BaseMessage):
    topic: str = "SIGNALS_READY"
    signals: list[SignalPayload]
    regime: str


# ─── Alpha ────────────────────────────────────────────────────────

class AlphaSignal(BaseModel):
    ticker: str
    raw_score: float
    llm_adjusted_score: float
    confidence: float
    rationale: str
    component_scores: dict[str, float] = Field(default_factory=dict)


class AlphaGeneratedMessage(BaseMessage):
    topic: str = "ALPHA_GENERATED"
    signals: list[AlphaSignal]
    regime: str


# ─── Sentiment ────────────────────────────────────────────────────

class SentimentSignal(BaseModel):
    ticker: str
    finbert_score: float
    llm_score: float | None
    combined_score: float
    article_count: int
    thematic_tags: list[str] = Field(default_factory=list)
    narrative_summary: str = ""


class SentimentUpdatedMessage(BaseMessage):
    topic: str = "SENTIMENT_UPDATED"
    signals: list[SentimentSignal]


# ─── Fundamentals ─────────────────────────────────────────────────

class FundamentalSignal(BaseModel):
    ticker: str
    score: float          # -1.0 to +1.0
    tier: str             # A / B / C
    piotroski_f: int | None = None
    beneish_m: float | None = None
    rationale: str = ""


class FundamentalsUpdatedMessage(BaseMessage):
    topic: str = "FUNDAMENTALS_UPDATED"
    signals: list[FundamentalSignal]


# ─── Macro ────────────────────────────────────────────────────────

class MacroOverlay(BaseModel):
    risk_on_score: float          # -1 to +1
    sector_biases: dict[str, float]
    duration_bias: float
    inflation_regime: str
    narrative: str


class MacroUpdatedMessage(BaseMessage):
    topic: str = "MACRO_UPDATED"
    overlay: MacroOverlay


# ─── Portfolio Optimization ───────────────────────────────────────

class TargetWeights(BaseModel):
    weights: dict[str, float]          # ticker -> target weight
    optimizer_used: str
    expected_return: float | None = None
    expected_vol: float | None = None
    expected_sharpe: float | None = None


class PositionSizingCompleteMessage(BaseMessage):
    topic: str = "POSITION_SIZING_COMPLETE"
    target_weights: TargetWeights
    regime: str


# ─── Risk ─────────────────────────────────────────────────────────

class RiskSnapshot(BaseModel):
    portfolio_var_95: float
    portfolio_var_975: float
    cvar_975: float
    current_drawdown: float
    max_drawdown: float
    concentration_hhi: float
    sharpe_rolling: float | None
    regime: str
    limit_breaches: list[str] = Field(default_factory=list)


class RiskBreachMessage(BaseMessage):
    topic: str = "RISK_BREACH"
    breach_type: str
    severity: str   # "warning" | "critical" | "emergency"
    details: str
    suggested_action: str


# ─── Orders ───────────────────────────────────────────────────────

class ProposedOrder(BaseModel):
    ticker: str
    side: str
    quantity: float
    order_type: str
    limit_price: float | None = None
    urgency: str = "normal"   # "normal" | "high" | "emergency"
    rationale: str = ""


class ComplianceReviewedMessage(BaseMessage):
    topic: str = "COMPLIANCE_REVIEWED"
    approved_orders: list[ProposedOrder]
    rejected_orders: list[dict[str, Any]]
    reasoning: str


class OrderSubmittedMessage(BaseMessage):
    topic: str = "ORDER_SUBMITTED"
    broker_order_id: str
    ticker: str
    side: str
    quantity: float
    order_type: str


class OrderFilledMessage(BaseMessage):
    topic: str = "ORDER_FILLED"
    broker_order_id: str
    ticker: str
    side: str
    filled_qty: float
    avg_fill_price: float
    commission: float
    slippage_est: float


# ─── CIO ──────────────────────────────────────────────────────────

class CIODirective(BaseModel):
    sector_allocations: dict[str, float]
    risk_budget: float
    banned_tickers: list[str]
    factor_tilts: dict[str, float]
    thesis: str
    confidence: float


class CIODirectiveIssuedMessage(BaseMessage):
    topic: str = "CIO_DIRECTIVE_ISSUED"
    directive: CIODirective


# ─── Optimization ─────────────────────────────────────────────────

class OptimizationCompleteMessage(BaseMessage):
    topic: str = "OPTIMIZATION_COMPLETE"
    agent_id: str
    best_params: dict[str, Any]
    best_score: float
    regime: str | None = None
