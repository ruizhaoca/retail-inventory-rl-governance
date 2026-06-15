import numpy as np

from inventory_rl.config import EnvironmentConfig, TrainingConfig
from inventory_rl.environment import InventoryEnv
from inventory_rl.q_learning import QLearningAgent, train_q_learning


def test_greedy_agent_chooses_largest_q_value():
    config = EnvironmentConfig()
    env = InventoryEnv(config)
    state = env.reset(seed=5)
    agent = QLearningAgent(config)
    agent.q[state] = np.array([0, 2, 1, 9, 3, 4, 5])
    assert agent.select_action(state, env) == 3


def test_agent_masks_orders_that_exceed_capacity():
    config = EnvironmentConfig(initial_inventory=24)
    env = InventoryEnv(config)
    state = env.reset(seed=5)
    agent = QLearningAgent(config)
    agent.q[state] = np.arange(7)
    assert agent.select_action(state, env) == 0


def test_short_training_updates_q_table():
    config = EnvironmentConfig(episode_horizon=10)
    training = TrainingConfig(episodes=25, seed=9)
    result = train_q_learning(config, training)
    assert np.any(result.agent.q != 0)
    assert result.episode_rewards.shape == (25,)
