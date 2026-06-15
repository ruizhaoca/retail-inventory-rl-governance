"""Plot generation for training, policy behavior, and evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import EnvironmentConfig
from .evaluation import EvaluationResult
from .q_learning import QLearningAgent, TrainingResult


COLORS = {
    "random": "#9e9e9e",
    "base_stock": "#4c78a8",
    "q_learning": "#2ca02c",
    "q_revenue_only_ablation": "#d62728",
}


def _rolling_mean(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    if len(values) < window:
        return np.arange(len(values)), values
    kernel = np.ones(window) / window
    return np.arange(window - 1, len(values)), np.convolve(values, kernel, mode="valid")


def plot_training(
    balanced: TrainingResult, revenue_only: TrainingResult, output_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    window = max(100, len(balanced.episode_rewards) // 100)
    for result, label, color in (
        (balanced, "Balanced reward", COLORS["q_learning"]),
        (revenue_only, "Revenue-only ablation", COLORS["q_revenue_only_ablation"]),
    ):
        x, reward = _rolling_mean(result.episode_rewards, window)
        _, fill_rate = _rolling_mean(result.episode_fill_rates, window)
        axes[0].plot(x + 1, reward, label=label, color=color)
        axes[1].plot(x + 1, fill_rate, label=label, color=color)

    axes[0].set(title=f"Training reward ({window}-episode mean)", xlabel="Episode", ylabel="Reward")
    axes[1].set(
        title=f"Training fill rate ({window}-episode mean)",
        xlabel="Episode",
        ylabel="Fill rate",
        ylim=(0.5, 1.01),
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def plot_standard_comparison(result: EvaluationResult, output_dir: Path) -> None:
    rows = [row for row in result.summary_rows if row["scenario"] == "standard"]
    policies = [str(row["policy"]) for row in rows]
    labels = [name.replace("_", "\n") for name in policies]
    metrics = (
        ("reward", "Mean business reward"),
        ("operating_profit", "Mean operating profit"),
        ("fill_rate", "Mean fill rate"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for axis, (metric, title) in zip(axes, metrics):
        values = [float(row[f"{metric}_mean"]) for row in rows]
        errors = [float(row[f"{metric}_ci95"]) for row in rows]
        axis.bar(
            labels,
            values,
            yerr=errors,
            capsize=3,
            color=[COLORS[name] for name in policies],
        )
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", labelsize=8)
        if metric == "fill_rate":
            axis.set_ylim(0.5, 1.01)
    fig.suptitle("Standard scenario: 95% confidence intervals")
    fig.tight_layout()
    fig.savefig(output_dir / "standard_policy_comparison.png", dpi=180)
    plt.close(fig)


def plot_stress_tests(result: EvaluationResult, output_dir: Path) -> None:
    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in result.summary_rows))
    policies = list(dict.fromkeys(str(row["policy"]) for row in result.summary_rows))
    x = np.arange(len(scenarios))
    width = 0.8 / len(policies)
    fig, axis = plt.subplots(figsize=(12, 5))
    for index, policy in enumerate(policies):
        values = [
            next(
                float(row["reward_mean"])
                for row in result.summary_rows
                if row["scenario"] == scenario and row["policy"] == policy
            )
            for scenario in scenarios
        ]
        axis.bar(
            x + (index - (len(policies) - 1) / 2) * width,
            values,
            width,
            label=policy.replace("_", " "),
            color=COLORS[policy],
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(
        title="Policy reward under operational stress tests",
        ylabel="Mean 60-day reward",
        xticks=x,
        xticklabels=[name.replace("_", "\n") for name in scenarios],
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "stress_test_rewards.png", dpi=180)
    plt.close(fig)


def plot_policy_heatmap(
    agent: QLearningAgent, config: EnvironmentConfig, output_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for regime, axis in enumerate(axes):
        actions = np.argmax(agent.q[:, regime, :, :], axis=-1)
        quantities = np.asarray(config.action_quantities)[actions]
        image = axis.imshow(
            quantities.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=max(config.action_quantities),
        )
        axis.set(
            title=f"{'High' if regime else 'Low'} demand regime",
            xlabel="On-hand inventory",
            ylabel="Period in 60-day horizon",
            yticks=np.arange(0, config.episode_horizon, 7),
            yticklabels=np.arange(1, config.episode_horizon + 1, 7),
        )
    fig.colorbar(image, ax=axes, label="Order quantity", shrink=0.85)
    fig.suptitle("Learned greedy replenishment policy")
    fig.subplots_adjust(left=0.08, right=0.90, bottom=0.12, top=0.84, wspace=0.16)
    fig.savefig(output_dir / "learned_policy_heatmap.png", dpi=180)
    plt.close(fig)
