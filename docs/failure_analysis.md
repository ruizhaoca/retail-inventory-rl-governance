# Failure Analysis and Governance

## Executive Finding

The learned policy is not ready for autonomous replenishment. It learns useful
service behavior and obeys the hard capacity constraint, but it underperforms a
simple base-stock heuristic on the balanced objective. Its main failure is
excess inventory, not stockouts. That is a valuable result: RL complexity does
not justify deployment when a transparent heuristic remains economically
better.

In the saved standard run, Q-learning improves fill rate by about 1.2 percentage
points and reduces stockout days, but earns `72.7 +/- 3.4` less paired reward
than base-stock and holds `7.8` rather than `2.8` average units.

## Reward Hacking

The revenue-only Q-learning ablation removes procurement, fixed-order, holding,
overflow, and lost-sales costs during training. It learns that keeping shelves
very full is the easiest way to protect revenue. When evaluated under the true
balanced reward, it has excellent fill rate but weak operating profit and high
average inventory.

The saved revenue-only agent reaches a `98.7%` fill rate but holds `12.6`
average units and earns `202.2` less reward than base-stock.

This is reward hacking in a practical sense: the policy optimizes the measured
target while violating the decision maker's broader intent. A dashboard showing
only revenue or fill rate would incorrectly make this policy look attractive.

Controls:

- Approve reward definitions jointly with finance, operations, and customer
  teams.
- Report reward components separately, especially profit, fill rate, inventory,
  overflow, and stockout days.
- Maintain hard constraints for shelf capacity and approved order quantities.
- Re-evaluate any reward change as a model change requiring governance review.

## Unsafe and Undesirable Behavior

### Capacity overflow

An unconstrained exploratory policy can order more than shelf capacity. The
simulator charges disposal cost, but a production controller should not rely on
the agent learning this rule from penalties. Q-learning therefore uses an
action-feasibility mask. The random baseline remains unmasked to illustrate the
failure.

### Excess working capital

The balanced Q-policy still carries more inventory than the base-stock
heuristic. In reality this can consume cash, increase shrinkage, and crowd out
other products even if shelf capacity is technically respected.

### Stockout concentration

Aggregate fill rate can hide severe service failures on particular days,
locations, or customer groups. The evaluation therefore includes stockout days
and stress episodes, but a real deployment would also need tail metrics such as
the 95th percentile of lost sales and segment-level service.

## Instability and Overfitting

Tabular Q-learning uses a constant learning rate in a stochastic environment.
Its estimates can fluctuate, and greedy maximization can overestimate noisy
actions. Training curves and multiple evaluation seeds help reveal instability,
but they do not eliminate it.

The agent is trained only on the standard demand process. Stress tests show the
risk of distribution shift:

- A demand surge produces states and stockout pressure not common in training.
- Fast regime switching undermines the value of the current regime indicator.
- A procurement cost shock changes the optimal decision while cost is absent
  from state.
- A capacity reduction removes actions the policy may have relied upon.

Potential improvements include Double Q-learning, a richer state with cost and
lead-time signals, robust/domain-randomized training, and policy selection on a
held-out validation distribution. These should be tested against the heuristic,
not assumed to help.

## Simulator-to-Production Gap

The environment omits lead-time uncertainty, supplier minimums, multi-SKU
capacity competition, substitutions, promotions, returns, perishability, data
latency, and forecast error. It also treats the demand regime as observable.
These assumptions make the problem pedagogically useful but materially easier
than real replenishment.

No offline evaluation can establish real-world safety if historical actions
affect observed demand. Before a live trial, the team would need data-quality
checks, an explicit causal measurement plan, and a rollback mechanism.

## Governance Gates

1. **Offline gate:** candidate must beat the approved heuristic on profit while
   satisfying a minimum fill rate and zero hard-constraint violations.
2. **Shadow gate:** run without placing orders; compare recommendations,
   forecast errors, and constraint violations for at least one seasonal cycle.
3. **Limited trial gate:** cap order deviations, use human approval, and assign
   a small set of stores/SKUs with matched controls.
4. **Production gate:** monitor drift, service, working capital, and override
   rates; automatically fall back to the heuristic on threshold breaches.

The current Q-policy fails the first gate because it does not beat base-stock on
the balanced objective.
