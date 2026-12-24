# CL869 · Learning how strongly the ball rebounds helped on repeats

[Protocol](PROTOCOL.md) · [Rooms](../../scripts/continual/power_rooms.py) · [Direct motor](../../scripts/continual/rebound_power.cjs) · [Simulation](../../scripts/continual/rebound_power.py) · [Replay](../../scripts/continual/rebound_power_score.py) · [Scores](results.json) · [Tests](../../tests/test_rebound_power.py)

The stronger joint controller increased second-contact speed on the weaker ball but sent more balls over the edge. **Reject it.** With the original inverse, using the preceding bounce estimate gave two more active pairs and two more runs through fourth. [CL870](../cl870_rebound_controls/README.md) checks the alternative explanations.

| 24 drops per role | Second / pair / fourth | Active / near 16 cm | Median run | Settled / edge / live | Median second speed at .72 / .82 mm/s |
|---|---|---|---:|---|---|
| Position reference | 19 / 16 / 10 | 60 / 17 | 2 | 10 / 5 / 9 | 117 / 171 |
| Power | 20 / 17 / 6 | 50 / 16 | 2 | 5 / 14 / 5 | 146 / 187 |
| Carry ratio | 19 / 18 / 12 | 63 / 19 | 2.5 | 8 / 7 / 9 | 169 / 197 |
| Power and carry | 20 / 17 / 6 | 50 / 20 | 2 | 5 / 14 / 5 | 198 / 202 |
| Power and reflected ratio | 20 / 16 / 6 | 50 / 18 | 2 | 5 / 14 / 5 | 149 / 197 |

Speed uses ten activated offers per ball. Four drops failed to activate in every arm. All 20 waiting tests held their prepared references. Each trial ends at two seconds. Open runs are censored. The same four CL864 room configurations now see 24 new drops and four waits with clustered losses, shifted camera bearings, fitted delays and assisted tilt preparation. Each independently prepared history gets A A B wait B A A. Each blade sees both orders of .72 and .82, with varying releases and recurrent disturbance. The mechanical state resets at each offer. No law, switch or block is given to the actor.

## Information and response

Keep [CL866](../cl866_flight_error/README.md) centering, wrist feedback and online CL864 joint response throughout. The first public optical confirmation gives an estimated ratio of separating to approaching normal speed relative to the measured paddle. Retain that one scalar on the next offer, keeping it on waits or absent observations. At the next provisional opening, scale estimated rise velocity by this ratio relative to .8 and use the revised time of flight and estimated loss to set the requested speed. New optical evidence supersedes the provisional request. Reflection uses the same saved estimate with its deviation from .8 negated. No change to permissions or limits.

The power readout applies [CL756](../cl756_bounded_response/README.md) bounded increments to the pitch and four simultaneous tool outcomes of CL761. Each impulse column contributes at most eight counts to the conditional mean. Solve for five outcome multipliers using a regularized convex log-cosh objective. Issue only the present three-joint change. This is a numerical inverse without backpropagation. The independent evaluator rebuilds the lagged matrix by convolution and verifies the outcome equations, current change, prior memory and optical update. It replays the reference with the previous controller, checks paired observations through divergence and reissues every stream against the simulated plant.

| Method | Jerk per speed | Reversals per moving s | Median excursion ° / total turns over 10 common expiries |
|---|---:|---:|---:|
| Reference | 693 | 19.90 | .149 / 10 |
| Power | 622 | 18.40 | .123 / 8 |
| Carry ratio | 691 | 19.96 | .088 / 7 |
| Power and carry | 627 | 19.31 | .193 / 11 |
| Power and reflected ratio | 659 | 17.85 | .111 / 11 |

The combined method failed both behavior and settling. The memory-only result is exploratory. No cross-task or physical claim. Use CL866 dependencies. Run `python -m scripts.continual.power_rooms`, `python -m scripts.continual.rebound_power` and `python -m scripts.continual.rebound_power_score`. Calibration, generation and final replay used 39.17, 329.33 and 46.76 Python CPU seconds excluding Node.
