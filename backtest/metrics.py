"""
Performance metrics & tearsheet generator.

Berekent alle professionele metrics die een hedgefund rapporteert:
- Return metrics: total, annualized, CAGR
- Risk metrics: vol, VaR, CVaR, max drawdown, calmar
- Risk-adjusted: Sharpe, Sortino, Information Ratio, Omega Ratio
- Factor exposure: alpha, beta (OLS vs benchmark)
- Trade analytics: hit rate, avg win/loss, profit factor
- Cost analytics: commissie, TOB, slippage impact
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PerformanceReport:
    # ─── Returns ──────────────────────────────────────────────────
    total_return: float = 0.0
    annualized_return: float = 0.0
    benchmark_total_return: float = 0.0
    benchmark_annualized: float = 0.0
    alpha: float = 0.0              # annualized alpha vs benchmark
    beta: float = 0.0

    # ─── Risk ─────────────────────────────────────────────────────
    annualized_vol: float = 0.0
    max_drawdown: float = 0.0
    avg_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    var_95: float = 0.0
    cvar_95: float = 0.0

    # ─── Risk-adjusted ────────────────────────────────────────────
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    information_ratio: float = 0.0
    omega_ratio: float = 0.0

    # ─── Trade analytics ──────────────────────────────────────────
    total_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    avg_holding_days: float = 0.0

    # ─── Kosten ───────────────────────────────────────────────────
    total_commission: float = 0.0
    total_tob: float = 0.0
    total_slippage: float = 0.0
    cost_drag_annualized: float = 0.0   # kosten als % van portfolio per jaar

    # ─── Overig ───────────────────────────────────────────────────
    start_date: str = ""
    end_date: str = ""
    trading_days: int = 0
    initial_capital: float = 0.0
    final_nav: float = 0.0
    monthly_returns: dict[str, float] = field(default_factory=dict)
    best_month: float = 0.0
    worst_month: float = 0.0
    positive_months_pct: float = 0.0

    def summary(self) -> str:
        lines = [
            f"{'-' * 55}",
            f"  BACKTEST PERFORMANCE REPORT",
            f"{'-' * 55}",
            f"  Period:          {self.start_date} to {self.end_date} ({self.trading_days}d)",
            f"  Initial capital: ${self.initial_capital:,.0f}",
            f"  Final NAV:       ${self.final_nav:,.0f}",
            f"{'-' * 55}",
            f"  RETURNS",
            f"    Total return:       {self.total_return:+.2%}",
            f"    Annualized:         {self.annualized_return:+.2%}",
            f"    Benchmark (buy&hold): {self.benchmark_total_return:+.2%}",
            f"    Alpha (annualized): {self.alpha:+.2%}",
            f"    Beta:               {self.beta:.3f}",
            f"{'-' * 55}",
            f"  RISK",
            f"    Annual volatility:  {self.annualized_vol:.2%}",
            f"    Max drawdown:       {self.max_drawdown:.2%}",
            f"    Max DD duration:    {self.max_drawdown_duration_days} days",
            f"    VaR (95%):          {self.var_95:.2%}",
            f"    CVaR (95%):         {self.cvar_95:.2%}",
            f"{'-' * 55}",
            f"  RISK-ADJUSTED",
            f"    Sharpe ratio:       {self.sharpe:.3f}",
            f"    Sortino ratio:      {self.sortino:.3f}",
            f"    Calmar ratio:       {self.calmar:.3f}",
            f"    Information ratio:  {self.information_ratio:.3f}",
            f"    Omega ratio:        {self.omega_ratio:.3f}",
            f"{'-' * 55}",
            f"  TRADES",
            f"    Total trades:       {self.total_trades}",
            f"    Win rate:           {self.win_rate:.1%}",
            f"    Avg win:            {self.avg_win:.2%}",
            f"    Avg loss:           {self.avg_loss:.2%}",
            f"    Profit factor:      {self.profit_factor:.2f}",
            f"{'-' * 55}",
            f"  COSTS (drag on performance)",
            f"    Commission:         ${self.total_commission:,.2f}",
            f"    TOB (Belgium):      ${self.total_tob:,.2f}",
            f"    Slippage:           ${self.total_slippage:,.2f}",
            f"    Cost drag p.a.:     {self.cost_drag_annualized:.2%}",
            f"{'-' * 55}",
            f"  MONTHLY RETURNS",
            f"    Best month:         {self.best_month:+.2%}",
            f"    Worst month:        {self.worst_month:+.2%}",
            f"    % Positive months:  {self.positive_months_pct:.1%}",
            f"{'-' * 55}",
        ]
        return "\n".join(lines)


def compute_metrics(
    nav_series: pd.Series,
    fills: list,
    benchmark_prices: pd.Series | None = None,
    initial_capital: float = 100_000.0,
    risk_free_rate: float = 0.02,       # ~gemiddelde 3M T-bill 2005-2025
    start_date: str = "",
    end_date: str = "",
) -> PerformanceReport:
    """Berekent alle metrics vanuit NAV tijdreeks + fill geschiedenis."""

    if len(nav_series) < 10:
        return PerformanceReport()

    # ─── Dagelijkse returns ───────────────────────────────────────
    returns = nav_series.pct_change().dropna()
    n_days = len(returns)
    trading_days_per_year = 252

    # ─── Total & annualized return ────────────────────────────────
    total_ret = (nav_series.iloc[-1] / nav_series.iloc[0]) - 1
    if isinstance(nav_series.index, pd.DatetimeIndex) and len(nav_series) > 1:
        years = (nav_series.index[-1] - nav_series.index[0]).days / 365.25
    else:
        years = n_days / trading_days_per_year
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0.0

    # ─── Volatility ───────────────────────────────────────────────
    ann_vol = float(returns.std() * np.sqrt(trading_days_per_year))

    # ─── Benchmark ────────────────────────────────────────────────
    bench_total = bench_ann = 0.0
    alpha = ann_ret
    beta = 0.0
    info_ratio = 0.0

    if benchmark_prices is not None and len(benchmark_prices) >= 10:
        bench_returns = benchmark_prices.pct_change().dropna()
        # Align
        common_idx = returns.index.intersection(bench_returns.index)
        if len(common_idx) > 10:
            p_ret = returns.loc[common_idx]
            b_ret = bench_returns.loc[common_idx]

            bench_total = float((1 + b_ret).prod() - 1)
            bench_yrs = len(b_ret) / trading_days_per_year
            bench_ann = (1 + bench_total) ** (1 / bench_yrs) - 1 if bench_yrs > 0 else 0.0

            # OLS alpha/beta
            cov = np.cov(p_ret.values, b_ret.values)
            beta = float(cov[0, 1] / (cov[1, 1] + 1e-10))
            alpha = ann_ret - beta * bench_ann

            # Information ratio
            excess = p_ret - b_ret
            if excess.std() > 0:
                info_ratio = float(excess.mean() / excess.std() * np.sqrt(trading_days_per_year))

    # ─── Sharpe & Sortino ─────────────────────────────────────────
    rf_daily = risk_free_rate / trading_days_per_year
    excess_returns = returns - rf_daily

    sharpe = float(excess_returns.mean() / returns.std() * np.sqrt(trading_days_per_year)) \
        if returns.std() > 0 else 0.0

    downside = returns[returns < rf_daily]
    sortino = float(excess_returns.mean() / downside.std() * np.sqrt(trading_days_per_year)) \
        if len(downside) > 0 and downside.std() > 0 else 0.0

    # ─── Drawdown ─────────────────────────────────────────────────
    cumret = (1 + returns).cumprod()
    rolling_max = cumret.cummax()
    drawdown = (cumret - rolling_max) / rolling_max
    max_dd = float(drawdown.min())
    avg_dd = float(drawdown[drawdown < 0].mean()) if (drawdown < 0).any() else 0.0

    # Max drawdown duration
    in_dd = drawdown < 0
    dd_duration = 0
    max_dd_duration = 0
    for is_dd in in_dd:
        if is_dd:
            dd_duration += 1
            max_dd_duration = max(max_dd_duration, dd_duration)
        else:
            dd_duration = 0

    # ─── Calmar ───────────────────────────────────────────────────
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0.0

    # ─── VaR & CVaR ───────────────────────────────────────────────
    var_95 = float(np.percentile(returns, 5))
    cvar_95 = float(returns[returns <= var_95].mean()) if (returns <= var_95).any() else var_95

    # ─── Omega ratio ──────────────────────────────────────────────
    threshold = rf_daily
    gains = returns[returns > threshold] - threshold
    losses = threshold - returns[returns <= threshold]
    omega = float(gains.sum() / losses.sum()) if losses.sum() > 0 else float("inf")

    # ─── Trade analytics ──────────────────────────────────────────
    win_rate = avg_win = avg_loss = profit_factor = 0.0
    total_trades = len(fills)

    if fills:
        trade_returns = []
        for fill in fills:
            if fill.side != "sell":
                continue
            cost_basis = getattr(fill, "avg_cost_at_fill", 0.0)
            if cost_basis <= 0:
                continue    # geen bekende kostprijs -> telt niet mee als trade
            trade_returns.append((fill.fill_price - cost_basis) / cost_basis)

        if trade_returns:
            tr = pd.Series(trade_returns)
            wins = tr[tr > 0]
            losses_tr = tr[tr < 0]
            win_rate = float(len(wins) / len(tr))
            avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
            avg_loss = float(losses_tr.mean()) if len(losses_tr) > 0 else 0.0
            profit_factor = float(wins.sum() / abs(losses_tr.sum())) if losses_tr.sum() != 0 else float("inf")

    # ─── Kosten ───────────────────────────────────────────────────
    total_commission = sum(getattr(f, "commission", 0) for f in fills)
    total_tob = sum(getattr(f, "tob_tax", 0) for f in fills)
    total_slippage = sum(getattr(f, "slippage", 0) for f in fills)
    total_costs = total_commission + total_tob + total_slippage
    cost_drag = (total_costs / initial_capital) / years if years > 0 else 0.0

    # ─── Monthly returns ──────────────────────────────────────────
    monthly = {}
    if isinstance(nav_series.index, pd.DatetimeIndex):
        monthly_nav = nav_series.resample("ME").last()
        monthly_ret = monthly_nav.pct_change().dropna()
        monthly = {
            idx.strftime("%Y-%m"): round(float(v), 6)
            for idx, v in monthly_ret.items()
        }

    monthly_vals = list(monthly.values())
    best_month = max(monthly_vals) if monthly_vals else 0.0
    worst_month = min(monthly_vals) if monthly_vals else 0.0
    positive_months = sum(1 for v in monthly_vals if v > 0) / len(monthly_vals) if monthly_vals else 0.0

    return PerformanceReport(
        total_return=round(total_ret, 6),
        annualized_return=round(ann_ret, 6),
        benchmark_total_return=round(bench_total, 6),
        benchmark_annualized=round(bench_ann, 6),
        alpha=round(alpha, 6),
        beta=round(beta, 4),
        annualized_vol=round(ann_vol, 6),
        max_drawdown=round(max_dd, 6),
        avg_drawdown=round(avg_dd, 6),
        max_drawdown_duration_days=max_dd_duration,
        var_95=round(var_95, 6),
        cvar_95=round(cvar_95, 6),
        sharpe=round(sharpe, 4),
        sortino=round(sortino, 4),
        calmar=round(calmar, 4),
        information_ratio=round(info_ratio, 4),
        omega_ratio=round(omega, 4),
        total_trades=total_trades,
        win_rate=round(win_rate, 4),
        avg_win=round(avg_win, 6),
        avg_loss=round(avg_loss, 6),
        profit_factor=round(profit_factor, 4),
        total_commission=round(total_commission, 2),
        total_tob=round(total_tob, 2),
        total_slippage=round(total_slippage, 2),
        cost_drag_annualized=round(cost_drag, 6),
        start_date=start_date,
        end_date=end_date,
        trading_days=n_days,
        initial_capital=initial_capital,
        final_nav=round(float(nav_series.iloc[-1]), 2),
        monthly_returns=monthly,
        best_month=round(best_month, 6),
        worst_month=round(worst_month, 6),
        positive_months_pct=round(positive_months, 4),
    )
