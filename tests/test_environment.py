import pytest

from inventory_rl.config import EnvironmentConfig
from inventory_rl.environment import InventoryEnv


def test_reward_accounting_for_known_demand():
    config = EnvironmentConfig(initial_inventory=5, episode_horizon=1)
    env = InventoryEnv(config)
    env.reset(seed=1)

    _, reward, terminated, info = env.step(action_index=2, demand_override=6)

    # Order four: available 9, sales 6, ending inventory 3.
    assert info["operating_profit"] == pytest.approx(48 - 12 - 0.75 - 1.05)
    assert reward == pytest.approx(info["operating_profit"])
    assert info["ending_inventory"] == 3
    assert terminated


def test_stockout_penalty_and_inventory_bounds():
    config = EnvironmentConfig(initial_inventory=1, episode_horizon=1)
    env = InventoryEnv(config)
    env.reset(seed=1)

    state, reward, _, info = env.step(action_index=0, demand_override=5)

    assert state[0] == 0
    assert info["lost_sales"] == 4
    assert info["stockout_penalty"] == 10
    assert reward == pytest.approx(8 - 10)
    assert 0 <= state[0] <= config.capacity


def test_reset_and_trajectory_are_seed_reproducible():
    first = InventoryEnv()
    second = InventoryEnv()
    state_a = first.reset(seed=42)
    state_b = second.reset(seed=42)
    assert state_a == state_b

    trajectory_a = [first.step(2)[:3] for _ in range(10)]
    trajectory_b = [second.step(2)[:3] for _ in range(10)]
    assert trajectory_a == trajectory_b

