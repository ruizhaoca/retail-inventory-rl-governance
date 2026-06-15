"""Baseline policies and common policy protocol."""

from typing import Protocol

import numpy as np

from .environment import InventoryEnv, State


class Policy(Protocol):
    def select_action(self, state: State, env: InventoryEnv) -> int:
        """Return an action index."""


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def select_action(self, state: State, env: InventoryEnv) -> int:
        del state
        return int(self.rng.integers(env.action_count))


class BaseStockPolicy:
    """Order toward a demand forecast plus a configurable safety buffer."""

    def __init__(self, safety_factor: float = 1.25):
        self.safety_factor = safety_factor

    def select_action(self, state: State, env: InventoryEnv) -> int:
        inventory, _, _ = state
        mean = env.expected_demand(state)
        target = min(env.config.capacity, int(np.ceil(mean + self.safety_factor * np.sqrt(mean))))
        desired = max(0, target - inventory)
        quantities = np.asarray(env.config.action_quantities)
        feasible = np.where(quantities + inventory <= env.config.capacity)[0]
        if feasible.size == 0:
            return 0
        return int(feasible[np.argmin(np.abs(quantities[feasible] - desired))])

