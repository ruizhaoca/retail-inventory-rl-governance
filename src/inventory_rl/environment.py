"""Small finite-horizon MDP for single-item retail replenishment."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import EnvironmentConfig

State = tuple[int, int, int]  # on-hand inventory, demand regime, period in horizon


@dataclass
class EpisodeMetrics:
    """Cumulative operational metrics collected during one episode."""

    reward: float = 0.0
    operating_profit: float = 0.0
    revenue: float = 0.0
    procurement_cost: float = 0.0
    holding_cost: float = 0.0
    stockout_penalty: float = 0.0
    overflow_cost: float = 0.0
    demand: int = 0
    sales: int = 0
    lost_sales: int = 0
    overflow_units: int = 0
    ordered_units: int = 0
    stockout_days: int = 0
    inventory_sum: int = 0
    days: int = 0

    def update(self, info: dict[str, Any]) -> None:
        for key in (
            "reward",
            "operating_profit",
            "revenue",
            "procurement_cost",
            "holding_cost",
            "stockout_penalty",
            "overflow_cost",
            "demand",
            "sales",
            "lost_sales",
            "overflow_units",
            "ordered_units",
            "stockout_days",
            "ending_inventory",
        ):
            target = "inventory_sum" if key == "ending_inventory" else key
            setattr(self, target, getattr(self, target) + info[key])
        self.days += 1

    def summary(self) -> dict[str, float]:
        fill_rate = self.sales / self.demand if self.demand else 1.0
        return {
            "reward": self.reward,
            "operating_profit": self.operating_profit,
            "fill_rate": fill_rate,
            "lost_sales": float(self.lost_sales),
            "stockout_days": float(self.stockout_days),
            "overflow_units": float(self.overflow_units),
            "ordered_units": float(self.ordered_units),
            "average_inventory": self.inventory_sum / max(self.days, 1),
        }


class InventoryEnv:
    """An observable-regime inventory MDP with same-day replenishment.

    Decision timing for day t:
    1. Observe on-hand inventory, demand regime, and period in the horizon.
    2. Choose an order quantity. It arrives before demand.
    3. Excess over shelf capacity is discarded and charged.
    4. Stochastic demand occurs; unmet demand is lost.
    5. Holding and service penalties are charged; the regime transitions.
    """

    def __init__(self, config: EnvironmentConfig | None = None):
        self.config = config or EnvironmentConfig()
        self.rng = np.random.default_rng()
        self.inventory = self.config.initial_inventory
        self.regime = 0
        self.t = 0

    @property
    def state(self) -> State:
        return self.inventory, self.regime, self.t

    @property
    def action_count(self) -> int:
        return len(self.config.action_quantities)

    def reset(self, seed: int | None = None) -> State:
        self.rng = np.random.default_rng(seed)
        self.inventory = min(self.config.initial_inventory, self.config.capacity)
        self.regime = int(self.rng.random() < self.config.high_regime_probability)
        self.t = 0
        return self.state

    def expected_demand(self, state: State | None = None) -> float:
        _, regime, period = state or self.state
        base = self.config.high_demand_mean if regime else self.config.low_demand_mean
        return base * self.config.day_factors[period % 7]

    def step(
        self, action_index: int, demand_override: int | None = None
    ) -> tuple[State, float, bool, dict[str, Any]]:
        if not 0 <= action_index < self.action_count:
            raise ValueError(f"action_index must be in [0, {self.action_count - 1}]")

        quantity = self.config.action_quantities[action_index]
        available = self.inventory + quantity
        overflow_units = max(0, available - self.config.capacity)
        available = min(available, self.config.capacity)

        demand = (
            int(demand_override)
            if demand_override is not None
            else int(self.rng.poisson(self.expected_demand()))
        )
        sales = min(available, demand)
        lost_sales = demand - sales
        ending_inventory = available - sales

        revenue = sales * self.config.selling_price
        procurement_cost = quantity * self.config.unit_cost
        order_cost = self.config.fixed_order_cost if quantity > 0 else 0.0
        holding_cost = ending_inventory * self.config.holding_cost
        stockout_penalty = lost_sales * self.config.stockout_penalty
        overflow_cost = overflow_units * self.config.overflow_disposal_cost
        operating_profit = (
            revenue - procurement_cost - order_cost - holding_cost - overflow_cost
        )
        reward = operating_profit - stockout_penalty

        self.inventory = ending_inventory
        self._advance_regime()
        self.t += 1
        terminated = self.t >= self.config.episode_horizon

        info: dict[str, Any] = {
            "reward": reward,
            "operating_profit": operating_profit,
            "revenue": revenue,
            "procurement_cost": procurement_cost + order_cost,
            "holding_cost": holding_cost,
            "stockout_penalty": stockout_penalty,
            "overflow_cost": overflow_cost,
            "demand": demand,
            "sales": sales,
            "lost_sales": lost_sales,
            "overflow_units": overflow_units,
            "ordered_units": quantity,
            "stockout_days": int(lost_sales > 0),
            "ending_inventory": ending_inventory,
        }
        return self.state, reward, terminated, info

    def _advance_regime(self) -> None:
        if self.rng.random() > self.config.regime_persistence:
            self.regime = int(self.rng.random() < self.config.high_regime_probability)
