"""Paired-seed evaluation utilities for policies and stress scenarios."""

from collections.abc import Iterable
from dataclasses import dataclass
import math

import numpy as np

from .config import EnvironmentConfig
from .environment import EpisodeMetrics, InventoryEnv
from .policies import Policy


METRICS = (
    "reward",
    "operating_profit",
    "fill_rate",
    "lost_sales",
    "stockout_days",
    "overflow_units",
    "ordered_units",
    "average_inventory",
)


@dataclass
class EvaluationResult:
    episode_rows: list[dict[str, float | int | str]]
    summary_rows: list[dict[str, float | str]]


def run_episode(policy: Policy, config: EnvironmentConfig, seed: int) -> dict[str, float]:
    env = InventoryEnv(config)
    state = env.reset(seed=seed)
    metrics = EpisodeMetrics()
    terminated = False
    while not terminated:
        action = policy.select_action(state, env)
        state, _, terminated, info = env.step(action)
        metrics.update(info)
    return metrics.summary()


def evaluate_policies(
    policies: dict[str, Policy],
    scenarios: dict[str, EnvironmentConfig],
    seeds: Iterable[int],
) -> EvaluationResult:
    """Evaluate every policy on the same scenario/seed pairs."""

    seed_list = list(seeds)
    episode_rows: list[dict[str, float | int | str]] = []
    for scenario_name, config in scenarios.items():
        for seed in seed_list:
            for policy_name, policy in policies.items():
                metrics = run_episode(policy, config, seed)
                episode_rows.append(
                    {"scenario": scenario_name, "policy": policy_name, "seed": seed, **metrics}
                )

    summary_rows: list[dict[str, float | str]] = []
    for scenario_name in scenarios:
        for policy_name in policies:
            subset = [
                row
                for row in episode_rows
                if row["scenario"] == scenario_name and row["policy"] == policy_name
            ]
            summary: dict[str, float | str] = {
                "scenario": scenario_name,
                "policy": policy_name,
                "episodes": float(len(subset)),
            }
            for metric in METRICS:
                values = np.asarray([float(row[metric]) for row in subset])
                mean = float(np.mean(values))
                sem = float(np.std(values, ddof=1) / math.sqrt(len(values)))
                summary[f"{metric}_mean"] = mean
                summary[f"{metric}_ci95"] = 1.96 * sem
            summary_rows.append(summary)
    return EvaluationResult(episode_rows, summary_rows)


def paired_lift(
    result: EvaluationResult,
    candidate: str,
    baseline: str,
    scenario: str = "standard",
) -> dict[str, float]:
    """Compute paired candidate-minus-baseline differences and 95% CIs."""

    rows = [row for row in result.episode_rows if row["scenario"] == scenario]
    by_key = {(str(row["policy"]), int(row["seed"])): row for row in rows}
    seeds = sorted(
        int(row["seed"]) for row in rows if row["policy"] == candidate
    )
    output: dict[str, float] = {}
    for metric in ("reward", "operating_profit", "fill_rate", "stockout_days"):
        differences = np.asarray(
            [
                float(by_key[(candidate, seed)][metric])
                - float(by_key[(baseline, seed)][metric])
                for seed in seeds
            ]
        )
        output[f"{metric}_lift_mean"] = float(np.mean(differences))
        output[f"{metric}_lift_ci95"] = float(
            1.96 * np.std(differences, ddof=1) / math.sqrt(len(differences))
        )
    return output
