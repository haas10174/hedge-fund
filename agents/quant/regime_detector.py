"""Regime Detector — Gaussian HMM on macro/vol features → 4 regimes."""
from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd

from agents.base.quant_agent import BaseQuantAgent
from config.constants import Regime
from messaging import topics
from messaging.bus import MessageBus
from messaging.schemas import RegimeDetectedMessage, RegimePayload

_REGIME_LABELS = [
    Regime.BULL_TRENDING,
    Regime.BEAR_TRENDING,
    Regime.HIGH_VOL_MEAN_REVERT,
    Regime.LOW_VOL_RANGE,
]


def _fit_hmm(features: np.ndarray, n_states: int = 4) -> tuple[Any, np.ndarray]:
    from hmmlearn.hmm import GaussianHMM
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=200,
        random_state=42,
    )
    model.fit(features)
    states = model.predict(features)
    return model, states


def _assign_regime_labels(model: Any, states: np.ndarray, features: np.ndarray) -> dict[int, str]:
    """Map HMM state indices to regime labels based on mean feature values."""
    n_states = model.n_components
    means = model.means_  # shape (n_states, n_features)

    # Feature[0] = returns, Feature[1] = vol — use vol to sort
    vol_idx = 1
    ret_idx = 0

    sorted_by_ret = np.argsort(means[:, ret_idx])[::-1]  # high return = bull
    label_map: dict[int, str] = {}

    # High return + low vol = bull trending
    # Negative return + low/med vol = bear trending
    # Any + very high vol = high vol mean revert
    # Low return + very low vol = low vol range

    vols = means[:, vol_idx]
    rets = means[:, ret_idx]

    assigned = set()
    # High vol state
    high_vol_state = int(np.argmax(vols))
    label_map[high_vol_state] = Regime.HIGH_VOL_MEAN_REVERT
    assigned.add(high_vol_state)

    remaining = [i for i in range(n_states) if i not in assigned]
    rets_remaining = [(i, rets[i]) for i in remaining]
    rets_remaining.sort(key=lambda x: x[1], reverse=True)

    # Highest return remaining = bull
    if rets_remaining:
        bull_state = rets_remaining[0][0]
        label_map[bull_state] = Regime.BULL_TRENDING
        assigned.add(bull_state)
        rets_remaining = rets_remaining[1:]

    # Lowest return remaining = bear
    if rets_remaining:
        bear_state = rets_remaining[-1][0]
        label_map[bear_state] = Regime.BEAR_TRENDING
        assigned.add(bear_state)
        rets_remaining = rets_remaining[:-1]

    # Remainder = low vol range
    for i, _ in rets_remaining:
        label_map[i] = Regime.LOW_VOL_RANGE

    return label_map


class RegimeDetectorAgent(BaseQuantAgent):
    agent_id_default = "regime_detector"

    def __init__(self, bus: MessageBus) -> None:
        super().__init__(self.agent_id_default, bus)
        self._model = None
        self._label_map: dict[int, str] = {}
        self._current_regime: str = Regime.LOW_VOL_RANGE
        self._days_in_regime: int = 0
        self._feature_history: list[list[float]] = []

    async def run(self) -> None:
        while not self._stop_event.is_set():
            if len(self._feature_history) >= 60:
                await self._detect()
            await self.sleep_until_stop(3600)  # run hourly; daily refit on new data

    def update_features(self, feature_row: list[float]) -> None:
        """
        Expected features per row:
        [daily_return, realized_vol, vix_level, yield_spread, credit_spread, momentum_20d]
        """
        self._feature_history.append(feature_row)
        if len(self._feature_history) > 504:  # 2 years
            self._feature_history = self._feature_history[-504:]

    async def _detect(self) -> None:
        features = np.array(self._feature_history)

        # Normalize
        mu = features.mean(axis=0)
        sigma = features.std(axis=0) + 1e-8
        features_norm = (features - mu) / sigma

        try:
            model, states = await self.run_in_process(_fit_hmm, features_norm, 4)
        except Exception as e:
            self._logger.warning("HMM fitting failed: %s", e)
            return

        label_map = _assign_regime_labels(model, states, features_norm)
        current_state = int(states[-1])
        new_regime = label_map.get(current_state, Regime.LOW_VOL_RANGE)

        changed = new_regime != self._current_regime
        if changed:
            self._days_in_regime = 1
        else:
            self._days_in_regime += 1

        self._model = model
        self._label_map = label_map
        self._current_regime = new_regime

        # Posterior probabilities for current observation
        last_obs = features_norm[-1:, :]
        log_probs = model.score_samples(last_obs)[1][0] if hasattr(model, 'score_samples') else {}
        probs = {label_map.get(i, str(i)): float(np.exp(model.score(features_norm[-1:]))) for i in range(4)}

        payload = RegimePayload(
            regime=new_regime,
            probabilities=probs,
            days_in_regime=self._days_in_regime,
            changed=changed,
        )

        msg = RegimeDetectedMessage(sender_agent_id=self.agent_id, payload=payload)
        await self.bus.publish(topics.REGIME_DETECTED, msg)

        if changed:
            self._logger.info("REGIME CHANGE → %s (was %s)", new_regime, self._current_regime)
        else:
            self._logger.debug("Regime: %s (day %d)", new_regime, self._days_in_regime)
