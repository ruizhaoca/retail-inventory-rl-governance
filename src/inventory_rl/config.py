"""Configuration objects and named evaluation scenarios."""

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class EnvironmentConfig:
    """Business and demand parameters for the inventory simulator."""

    capacity: int = 24
    action_quantities: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12)
    episode_horizon: int = 60
    selling_price: float = 8.0
    unit_cost: float = 3.0
    fixed_order_cost: float = 0.75
    holding_cost: float = 0.35
    stockout_penalty: float = 2.5
    overflow_disposal_cost: float = 4.0
    low_demand_mean: float = 3.0
    high_demand_mean: float = 7.0
    high_regime_probability: float = 0.35
    regime_persistence: float = 0.88
    day_factors: tuple[float, ...] = (0.85, 0.90, 0.95, 1.00, 1.10, 1.30, 1.20)
    initial_inventory: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for tabular Q-learning."""

    episodes: int = 80_000
    alpha: float = 0.15
    gamma: float = 0.98
    epsilon_start: float = 1.0
    epsilon_end: float = 0.03
    epsilon_decay_fraction: float = 0.80
    seed: int = 2026
    evaluation_episodes: int = 500

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluation_scenarios(base: EnvironmentConfig) -> dict[str, EnvironmentConfig]:
    """Return in-distribution and operational stress-test environments."""

    return {
        "standard": base,
        "demand_surge": replace(
            base,
            low_demand_mean=4.5,
            high_demand_mean=10.5,
            high_regime_probability=0.60,
        ),
        "volatile_demand": replace(base, regime_persistence=0.55),
        "cost_shock": replace(base, unit_cost=5.25),
        "capacity_reduction": replace(base, capacity=16, initial_inventory=8),
    }
