"""Walk-forward validation engine — rolling and anchored window support."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class WFWindow:
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class WalkForwardReport:
    windows: list[WFWindow]
    mean_sharpe: float
    std_sharpe: float
    robustness_score: float  # % windows with positive sharpe
    regime_breakdown: dict[str, float]


def run_walk_forward(
    returns: pd.DataFrame,
    strategy_fn: Callable[[pd.DataFrame, dict], pd.Series],
    params: dict[str, Any],
    train_window: int = 252,
    test_window: int = 63,
    anchored: bool = False,
) -> WalkForwardReport:
    """
    Run walk-forward validation.

    strategy_fn: receives (train_returns, params) -> test_portfolio_returns
    """
    n = len(returns)
    windows: list[WFWindow] = []

    i = train_window
    while i + test_window <= n:
        train_start = 0 if anchored else i - train_window
        train_end = i
        test_end = i + test_window

        train = returns.iloc[train_start:train_end]
        test_df = returns.iloc[train_end:test_end]

        try:
            portfolio_returns = strategy_fn(train, params)
            sharpe = _sharpe(portfolio_returns)
            sortino = _sortino(portfolio_returns)
            max_dd = _max_drawdown(portfolio_returns)
        except Exception as e:
            logger.warning("WF window %d failed: %s", i, e)
            sharpe = sortino = max_dd = 0.0

        windows.append(WFWindow(
            train_start=train_start,
            train_end=train_end,
            test_start=train_end,
            test_end=test_end,
            sharpe=sharpe,
            sortino=sortino,
            max_drawdown=max_dd,
            params=params.copy(),
        ))

        i += test_window

    if not windows:
        return WalkForwardReport(windows=[], mean_sharpe=0, std_sharpe=0, robustness_score=0, regime_breakdown={})

    sharpes = [w.sharpe for w in windows]
    return WalkForwardReport(
        windows=windows,
        mean_sharpe=float(np.mean(sharpes)),
        std_sharpe=float(np.std(sharpes)),
        robustness_score=float(sum(1 for s in sharpes if s > 0) / len(sharpes)),
        regime_breakdown={},
    )


def _sharpe(returns: pd.Series, rf: float = 0.0) -> float:
    if len(returns) < 5 or returns.std() == 0:
        return 0.0
    return float((returns.mean() - rf / 252) / returns.std() * np.sqrt(252))


def _sortino(returns: pd.Series, rf: float = 0.0) -> float:
    downside = returns[returns < 0]
    if len(downside) < 2 or downside.std() == 0:
        return 0.0
    return float((returns.mean() - rf / 252) / downside.std() * np.sqrt(252))


def _max_drawdown(returns: pd.Series) -> float:
    cumret = (1 + returns).cumprod()
    roll_max = cumret.cummax()
    dd = (cumret - roll_max) / roll_max
    return float(dd.min())
