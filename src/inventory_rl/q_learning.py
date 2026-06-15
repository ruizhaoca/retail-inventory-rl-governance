"""Tabular Q-learning agent and training loop."""

from dataclasses import dataclass
from bisect import bisect_right

import numpy as np

from .config import EnvironmentConfig, TrainingConfig
from .environment import EpisodeMetrics, InventoryEnv, State


@dataclass
class TrainingResult:
    agent: "QLearningAgent"
    episode_rewards: np.ndarray
    episode_fill_rates: np.ndarray
    epsilons: np.ndarray


class QLearningAgent:
    """Finite-state epsilon-greedy Q-learning policy."""

    def __init__(self, env_config: EnvironmentConfig, seed: int = 0):
        self.action_quantities = env_config.action_quantities
        self.capacity = env_config.capacity
        self.q = np.zeros(
            (
                self.capacity + 1,
                2,
                env_config.episode_horizon,
                len(self.action_quantities),
            )
        )
        self.rng = np.random.default_rng(seed)

    def select_action(
        self, state: State, env: InventoryEnv, epsilon: float = 0.0
    ) -> int:
        feasible_count = self._feasible_action_count(state, env.config.capacity)
        if self.rng.random() < epsilon:
            return int(self.rng.integers(feasible_count))
        return int(np.argmax(self.q[state][:feasible_count]))

    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        terminated: bool,
        alpha: float,
        gamma: float,
    ) -> None:
        feasible_count = self._feasible_action_count(next_state, self.capacity)
        next_value = (
            0.0 if terminated else float(np.max(self.q[next_state][:feasible_count]))
        )
        target = reward + gamma * next_value
        self.q[state + (action,)] += alpha * (target - self.q[state + (action,)])

    def _feasible_action_count(self, state: State, capacity: int) -> int:
        return bisect_right(self.action_quantities, capacity - state[0])

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            q_values=self.q,
            action_quantities=np.asarray(self.action_quantities),
            capacity=self.capacity,
        )

    @classmethod
    def load(cls, path: str, env_config: EnvironmentConfig) -> "QLearningAgent":
        saved = np.load(path)
        agent = cls(env_config)
        agent.q = saved["q_values"]
        return agent


def epsilon_for_episode(episode: int, config: TrainingConfig) -> float:
    decay_episodes = max(1, int(config.episodes * config.epsilon_decay_fraction))
    progress = min(episode / decay_episodes, 1.0)
    return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)


def train_q_learning(
    env_config: EnvironmentConfig, training_config: TrainingConfig
) -> TrainingResult:
    env = InventoryEnv(env_config)
    agent = QLearningAgent(env_config, seed=training_config.seed)
    rewards = np.zeros(training_config.episodes)
    fill_rates = np.zeros(training_config.episodes)
    epsilons = np.zeros(training_config.episodes)

    seed_rng = np.random.default_rng(training_config.seed)
    for episode in range(training_config.episodes):
        epsilon = epsilon_for_episode(episode, training_config)
        state = env.reset(seed=int(seed_rng.integers(0, 2**31 - 1)))
        metrics = EpisodeMetrics()
        terminated = False
        while not terminated:
            action = agent.select_action(state, env, epsilon=epsilon)
            next_state, reward, terminated, info = env.step(action)
            agent.update(
                state,
                action,
                reward,
                next_state,
                terminated,
                training_config.alpha,
                training_config.gamma,
            )
            metrics.update(info)
            state = next_state

        summary = metrics.summary()
        rewards[episode] = summary["reward"]
        fill_rates[episode] = summary["fill_rate"]
        epsilons[episode] = epsilon

    return TrainingResult(agent, rewards, fill_rates, epsilons)
