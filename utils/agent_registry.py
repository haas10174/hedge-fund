"""
Centrale agent registry — bijhoudt live status van alle agents.
Gedeeld geheugen tussen main.py en dashboard.
Geschreven naar een JSON bestand zodat dashboard het kan lezen zonder live verbinding.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).parent.parent / "agent_status.json"
_lock = threading.Lock()


def update_agent(
    agent_id: str,
    status: str,                    # running | idle | error | stopped
    last_action: str = "",
    last_action_time: str = "",
    metrics: dict[str, Any] | None = None,
) -> None:
    with _lock:
        data = _load()
        data[agent_id] = {
            "status": status,
            "last_action": last_action[:100],
            "last_action_time": last_action_time or datetime.utcnow().isoformat(),
            "metrics": metrics or {},
            "updated_at": datetime.utcnow().isoformat(),
        }
        _save(data)


def get_all() -> dict[str, dict]:
    return _load()


def get_agent(agent_id: str) -> dict:
    return _load().get(agent_id, {"status": "offline"})


def set_all_offline() -> None:
    with _lock:
        data = _load()
        for agent_id in data:
            data[agent_id]["status"] = "offline"
        _save(data)


def _load() -> dict:
    if not REGISTRY_PATH.exists():
        return {}
    try:
        with open(REGISTRY_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save(data: dict) -> None:
    with open(REGISTRY_PATH, "w") as f:
        json.dump(data, f, indent=2)
