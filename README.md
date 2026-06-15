# Retail Inventory Replenishment with Tabular Q-Learning

A reproducible sequential-decision study for a single-item retailer. The project
trains a tabular Q-learning replenishment policy, compares it with random and
forecast-based baselines, probes edge scenarios, and asks the important business
question: **is the learned policy actually ready to deploy?**

The answer from the saved run is **no**. Q-learning improves service relative to
the heuristic, but carries too much inventory and earns less business reward.
The recommended next step is a governed shadow trial, not autonomous ordering.

## Quick Start

Python 3.10+ is required. A full run trains two small agents in a few minutes on
a normal laptop and is designed to remain well below the 10-15 minute limit.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python run_experiment.py
```

For a fast pipeline check:

```bash
python run_experiment.py --episodes 500 --eval-episodes 25 --output-dir smoke_artifacts
```

The repository includes a full saved run in [`artifacts/`](artifacts/), so a
grader does not need to retrain either agent.

## Decision Framing

Each episode represents 60 trading days for one SKU. Replenishment is delivered
the same day, before demand. This abstracts a store ordering from a nearby
distribution center.

| MDP element | Design |
|---|---|
| State | `(on_hand inventory, observed demand regime, period in horizon)` |
| Action | Order `0, 2, 4, 6, 8, 10, or 12` units |
| Reward | Operating profit minus a shadow penalty for lost sales |
| Transition | Order arrives, stochastic Poisson demand occurs, inventory falls, demand regime may switch, day advances |
| Horizon | 60 days; discount factor `0.98` |
| Demand | Low/high Markov regime plus weekday/weekend seasonality derived from period |
| Safety constraint | Learned policies cannot choose an order that exceeds shelf capacity |

The balanced one-day reward is

```text
sales * selling_price
- order_quantity * unit_cost
- fixed_order_cost_if_any
- ending_inventory * holding_cost
- overflow_units * disposal_cost
- lost_sales * service_shadow_cost
```

`operating_profit` excludes the lost-sales shadow cost and is reported
separately. This prevents the analysis from disguising an invented service
penalty as accounting profit.

The state is intentionally small and interpretable: `25 * 2 * 60 = 3,000`
states and seven actions. Including the period makes the finite-horizon process
Markov: it reveals both weekday and time remaining. The environment is not
intended as a supply-chain digital twin. It is a controlled test bed for
reasoning about reward design, policy behavior, evaluation, and governance.

## Policies

- **Random:** a deliberately weak sanity-check baseline. It can issue overflow
  orders, making the cost of uncontrolled behavior visible.
- **Base-stock:** orders toward the regime/day demand forecast plus a
  `1.25 * sqrt(mean demand)` safety buffer. This is the serious business
  baseline.
- **Q-learning:** epsilon-greedy tabular Q-learning with capacity action masking.
- **Revenue-only Q ablation:** trained with revenue as its only objective, then
  evaluated under the balanced business reward. This demonstrates reward
  hacking through overstocking.

The Q-learning update is:

```text
Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
```

with `alpha=0.15`, `gamma=0.98`, and linearly decayed epsilon from `1.0` to
`0.03`. Exploration occurs only among capacity-feasible actions. Capacity is a
hard operational rule, not something the reward should merely encourage.

## Evaluation Design

All policies face the same 500 random seeds in every scenario. Reported 95%
confidence intervals use episode-level standard errors. The paired Q-minus-
base-stock difference is also reported; pairing removes avoidable demand noise.

Evaluation covers:

- **Standard:** same distribution used for training.
- **Demand surge:** larger means and more frequent high-demand periods.
- **Volatile demand:** regimes switch much more often.
- **Cost shock:** procurement cost rises, but cost is absent from the policy
  state, deliberately exposing non-stationarity.
- **Capacity reduction:** shelf capacity falls from 24 to 16 units.

Metrics include balanced reward, operating profit, fill rate, lost sales,
stockout days, overflow, ordered units, and average inventory. See
[`artifacts/RESULTS.md`](artifacts/RESULTS.md) for saved-run numbers and
[`docs/failure_analysis.md`](docs/failure_analysis.md) for interpretation.

## Saved Plots

| Plot | Purpose |
|---|---|
| [`training_curves.png`](artifacts/training_curves.png) | Reward and fill-rate learning behavior |
| [`standard_policy_comparison.png`](artifacts/standard_policy_comparison.png) | Standard-scenario reward, profit, and service |
| [`stress_test_rewards.png`](artifacts/stress_test_rewards.png) | Distribution-shift comparison |
| [`learned_policy_heatmap.png`](artifacts/learned_policy_heatmap.png) | Interpretable action map by state |

Raw episode-level data and compact summaries are CSV files in `artifacts/`.
The compressed Q-tables and exact run configuration are saved there too.
The training-curve lines use each agent's own reward definition, so their
levels are intentionally not directly comparable; the common business objective
is used in every evaluation plot and table.

## Repository Structure

```text
.
|-- .github/workflows/tests.yml
|-- artifacts/                  # Saved full run: data, plots, and Q-tables
|-- docs/
|   `-- failure_analysis.md
|-- reports/
|   |-- business_memo.md
|   `-- business_memo.pdf
|-- src/inventory_rl/
|   |-- config.py               # Parameters and stress scenarios
|   |-- environment.py          # MDP and reward accounting
|   |-- evaluation.py           # Paired evaluation and confidence intervals
|   |-- pipeline.py             # End-to-end experiment
|   |-- plotting.py
|   |-- policies.py             # Random and base-stock baselines
|   `-- q_learning.py
|-- tests/
|-- pyproject.toml
|-- requirements.txt
`-- run_experiment.py
```

## Reproducibility Notes

- The default experiment seed is `2026`; evaluation seeds are saved indirectly
  through `evaluation_episodes.csv`.
- `run_config.json` records all environment and training parameters.
- NumPy is pinned below version 2 because some common laptop Matplotlib builds
  still use the NumPy 1.x binary interface.
- No GPU, Gymnasium, or external data is required.
- Tests verify reward accounting, state bounds, seeded trajectories, greedy
  action selection, capacity masking, and that training updates the Q-table.

## Limitations

The simulator assumes one SKU, observable demand regimes, immediate supply,
stationary customer response, and no substitution or perishability. The
Q-policy has no procurement cost in its state and cannot adapt correctly to a
cost shock. Confidence intervals quantify simulation uncertainty, not model
risk or real-world causal validity.

The deployment argument and required controls are in
[`reports/business_memo.md`](reports/business_memo.md).
