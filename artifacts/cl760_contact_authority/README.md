# CL760 · By 100 ms most of the height shortfall is already committed

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/contact_authority.py) · [Results](results.json)

**A late command has little power to restore height.** At the last read at least 100 ms before impact, 117 of 121 current speed requests exceeded even an optimistic speed envelope. Across 139 recorded impacts only three envelopes still reached the 16 cm target in that one hit. The median required normal speed was 499 mm/s. The median optimistic maximum was 164 mm/s. The controller's request was typically **below** the speed needed to reach 16 cm yet above this short-horizon maximum.

| Actual contact | Count / failures | Failures with room at ≥167 ms | At ≥100 ms | At ≥67 ms | 16 cm attainable by speed at ≥100 ms |
|---|---:|---:|---:|---:|---:|
| Second | 48 / 16 | 16 | 16 | 2 | 0 |
| Third | 48 / 20 | 15 | 4 | 1 | 1 |
| Fourth | 43 / 30 | 10 | 8 | 3 | 2 |

All [CL759](../cl759_tool_prior/README.md) drift and frozen mean trajectories. Twelve releases × two tools × two controllers. Five fourth impacts absent. Same release and earlier physical history can appear more than once. Room means the upper speed estimate reaches the normal speed for a 45 mm rise and exceeds 50 mm/s. It is an optimistic condition. On the 36 failed seconds and thirds combined, 20 still had room at 100 ms. For third hits alone the rapid loss from 15 to four makes earlier preparation important. The observed first approach and low first rebound constrain later recoveries.

At ≥100 ms all 84 live requests following a rise below 100 mm exceeded the upper estimate. No 160 mm target was attainable on the 102 such contacts in this approximation. Median absolute timing error was 20.7 ms vs 9.8 on 37 higher ones. Rigid and flexible had 52/69 and 21/70 qualifying contacts. Of 17 and 49 failures respectively, 12 and 16 had room. Median absolute timing errors for live requests were 12.4 ms on ordinary rolled camera and 21.4 ms on the slow view. This split also changes which later flights survived.

## What the analysis can establish

Reissue the public policy and simulate unchanged through the first four rises. At each actual collision hold the incoming state and normal fixed. The vertical velocity needed for rise h is approximated by √(2gh). Divide the difference from actual outgoing vertical velocity by (1 + restitution) times the vertical normal component. Add the result to the original normal speed. Contact height is relative to impact. The formula ignores small time discretization of gravity.

Use the [CL737](../cl737_crossing_room/README.md) linear response including the selected simulated blade at that time. Maximize the linear speed contribution of remaining writes, anchoring the result at the realized speed. Keep all actions before the preceding impact fixed. Use continuous increments subject to the eight-count rate and 34-count position bound. Optionally restrict pitch to within one degree of the current request. Of the 121 live ≥100 ms requests, 100 left room for that pitch constraint and three still reached the 160 mm speed. Missing, expired or prior-contact requests are omitted from request errors. All impacts remain in the main speed envelope.

This calculation uses hidden parameters and full histories **only in the evaluator**. It holds the time, nonlinear motion, angle effects, residual settling perturbation and local contact geometry at the realized values. A changed command would also change the collision, measured feedback and often the flight. This cannot certify a physical limit or a feasible trajectory. [CL761](../cl761_common_lift/README.md) tests a direct policy under its own observations.

About 5.75 Python CPU seconds excluding Node. Requires SciPy.

```sh
python -m scripts.continual.contact_authority
python -m pytest -q tests/test_contact_authority.py
```
