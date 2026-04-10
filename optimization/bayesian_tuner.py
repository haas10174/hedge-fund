"""Bayesian hyperparameter tuning via Optuna — one study per agent/component."""
from __future__ import annotations

import logging
from typing import Any, Callable

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = logging.getLogger(__name__)


class BayesianTuner:
    """
    Manages Optuna studies. Each agent has its own study.
    Objective: out-of-sample Sharpe from walk-forward.
    """

    def __init__(self, db_url: str = "sqlite:///./optuna_studies.db") -> None:
        self._db_url = f"sqlite:///{db_url}" if not db_url.startswith("sqlite") else db_url
        self._studies: dict[str, optuna.Study] = {}

    def get_or_create_study(self, study_name: str) -> optuna.Study:
        if study_name not in self._studies:
            self._studies[study_name] = optuna.create_study(
                study_name=study_name,
                storage=self._db_url,
                load_if_exists=True,
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
            )
        return self._studies[study_name]

    def tune(
        self,
        study_name: str,
        objective_fn: Callable[[optuna.Trial], float],
        n_trials: int = 50,
    ) -> dict[str, Any]:
        study = self.get_or_create_study(study_name)
        study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=False)
        best = study.best_params
        logger.info("Tuning '%s' done: score=%.4f params=%s", study_name, study.best_value, best)
        return best

    def get_best_params(self, study_name: str) -> dict[str, Any]:
        study = self.get_or_create_study(study_name)
        try:
            return study.best_params
        except ValueError:
            return {}


# ─── Pre-defined objective functions ──────────────────────────────

def regime_detector_objective(returns_df, trial: optuna.Trial) -> float:
    from optimization.walk_forward import run_walk_forward
    import pandas as pd
    import numpy as np

    n_states = trial.suggest_int("n_states", 2, 6)
    train_window = trial.suggest_int("train_window", 126, 504, step=63)

    def strategy(train: pd.DataFrame, params: dict) -> pd.Series:
        # Equal weight portfolio as baseline for regime scoring
        return train.mean(axis=1)

    report = run_walk_forward(
        returns_df,
        strategy_fn=strategy,
        params={"n_states": n_states},
        train_window=train_window,
        test_window=63,
    )
    return report.mean_sharpe


def portfolio_optimizer_objective(returns_df, trial: optuna.Trial) -> float:
    from optimization.walk_forward import run_walk_forward, _hrp
    import pandas as pd
    import numpy as np

    lookback = trial.suggest_int("lookback", 63, 504, step=63)
    max_pos = trial.suggest_float("max_position_pct", 0.02, 0.10, step=0.01)

    def strategy(train: pd.DataFrame, params: dict) -> pd.Series:
        ret = train.tail(params["lookback"])
        weights = _hrp(ret.values, ret.columns.tolist())
        w_series = pd.Series(weights)
        w_series = w_series.clip(0, params["max_position_pct"])
        w_series = w_series / w_series.sum()
        # Apply to next period
        return (train * w_series).sum(axis=1)

    report = run_walk_forward(
        returns_df,
        strategy_fn=strategy,
        params={"lookback": lookback, "max_position_pct": max_pos},
        train_window=lookback,
        test_window=63,
    )
    return report.mean_sharpe
