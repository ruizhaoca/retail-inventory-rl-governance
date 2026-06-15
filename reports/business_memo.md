# Business Memo: Retail Replenishment Agent

**To:** VP Retail Operations and Model Risk Committee  
**From:** Decision Science Team  
**Subject:** Recommendation to shadow, not deploy, the Q-learning replenishment policy  
**Decision:** Shadow under controls; retain base-stock as the operating policy

## Recommendation

Do not deploy the Q-learning agent for autonomous ordering. Move it into a
time-boxed shadow evaluation only if the business wants to continue developing
the approach. The forecast-based base-stock policy should remain the production
default.

The Q-agent learns useful service behavior, substantially outperforms random
ordering, and obeys the shelf-capacity constraint. However, it does not clear
the key deployment gate. In the standard-scenario evaluation, it earns `1,150.4`
balanced reward versus `1,223.1` for base-stock, a paired gap of
`-72.7 +/- 3.4`. It improves fill rate from `96.7%` to `97.9%` and cuts
stockout days from `5.0` to `2.7`, but average inventory rises from `2.8` to
`7.8` units. Better service does not compensate for the additional inventory
cost under the approved reward weights.

## Evidence and Business Interpretation

The study models a single retail SKU over 60-day episodes. Each morning the
policy observes on-hand inventory, the low/high demand regime, and the period in
the decision horizon, then orders zero to 12 units. The balanced reward includes
revenue, procurement and ordering costs, holding cost, overflow disposal, and a
shadow cost for lost sales. Operating profit is reported separately so the
service assumption remains transparent.

Q-learning was evaluated against random ordering and a serious base-stock
heuristic using the same seeds. Tests covered the training distribution, demand
surge, demand volatility, procurement cost shock, and reduced capacity. The
base-stock policy remained transparent, inexpensive, and economically stronger.

A revenue-only Q-agent demonstrates the reward-design risk. It reaches a
`98.7%` fill rate by averaging `12.6` units in inventory, but earns only
`1,020.9` balanced reward. It optimizes the measured target while violating the
business's broader intent. Any production reward must therefore be jointly
approved by finance, operations, and model risk, with each component visible in
monitoring.

Stress tests expose distribution-shift risk. Procurement cost is absent from the
current state, so the policy cannot adapt correctly to a cost shock. During the
demand surge, Q-learning's fill rate falls to `86.6%` while base-stock retains
`95.7%`. Demand surges, capacity changes, and cost changes are normal operating
events, not exotic exceptions.

## Conditions for a Shadow Trial

A shadow trial should recommend orders without placing them and run for at least
one relevant seasonal cycle. It should compare Q-learning with the existing
heuristic on:

- realized profit, working capital, and average inventory;
- fill rate, lost sales, and tail stockout events;
- order volatility, human overrides, and blocked recommendations;
- performance by store, SKU class, and demand regime;
- drift in demand, cost, lead time, and forecast error.

Hard action constraints must remain independent of the model. Recommendations
should be logged with state, action, expected value, and reason codes.

## Go/No-Go Gates

Advance from shadow mode only if the agent beats base-stock on held-out
operating profit, satisfies an agreed service floor, has no hard-constraint
violations, and remains stable under realistic stress tests. Any limited live
trial would still require capped order deviations, human approval, matched
control stores, and an automatic fallback to base-stock.

Reject or redesign the agent if it continues to carry excess inventory,
performance depends strongly on reward weights, or cost and demand drift cannot
be represented in state. A richer simulator may help, but complexity is not a
business benefit by itself.

## Decision

**Shadow, with base-stock retained as the production policy.** The current work
is a useful research prototype and demonstration of reward and governance risks,
but it is not yet a superior or sufficiently robust replenishment control.
