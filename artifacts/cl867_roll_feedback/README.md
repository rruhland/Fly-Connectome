# CL867 · Better wrist tracking displaced an active fourth strike

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/roll_feedback.cjs) · [Simulation](../../scripts/continual/roll_feedback.py) · [Independent reconstruction](../../scripts/continual/roll_feedback_score.py) · [Scores](results.json) · [Tests](../../tests/test_roll_feedback.py)

**Reject this wrist update for play.** Under [CL866](../cl866_flight_error/README.md) position centering, the table inverse sometimes moved the wrist away from its request. Replacing that joint's readout reduced mean absolute error at 48 matched contacts from .534° to .091° with online learning. Following the requested angle directly achieved .078°. Both lost the active fourth on 86409. Neither changed the seven second strikes or five pairs on eight offers, the missed release, the three runs open after four seconds, or the four silent waits.

| Roll readout | Error ° | Active / near 16 cm | Fourth | Median run | Measured jerk/speed | Reversals/s | Excursion ° / turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table inverse | .534 | 38 / 23 | 4 | 2.5 | 718 | 17.65 | .043 / 3 |
| Follow angle | .078 | 37 / 23 | 3 | 2 | 768 | 18.46 | .005 / 0 |
| Prior response | .113 | 37 / 21 | 3 | 2 | 743 | 15.00 | .005 / 2 |
| Online | .091 | 37 / 22 | 3 | 2 | 699 | 15.37 | .005 / 2 |
| Delayed feedback | .115 | 38 / 24 | 4 | 2.5 | 802 | 15.00 | .005 / 2 |

On 86409, online reduced fourth-contact distance from center from 70 to 36 mm, but upward surface speed fell from 117 to just under 50 mm/s. Four additional passive contacts followed as the ball settled. A count of collisions alone would reward this loss. The delayed control retained the active hit. Movement uses the first two seconds and settling covers 500 ms at four common expiries.

Given the wrist request and predicted time remaining, regress encoder changes on the last eight target changes. Integrate predicted pending motion and distribute the remaining angle error according to the response to each possible increment. Issue only the current increment subject to the original limits. Without an eligible request the alternatives relax toward neutral while permitted. The phase control learns from observations delayed one exchange. Replay checks weights by a batch solve and compares an independent lag matrix to the online adjustment. The evaluator compares the last request 67–200 ms before impact to the angle interpolated between measured reads. Each controller changes its subsequent observations and timing. The simplified wrist motor and calibration assistance remain. No generalization or real-world claim.

Run `python -m scripts.continual.roll_feedback` and `python -m scripts.continual.roll_feedback_score` using CL866 dependencies. Generation and scoring took 245.92 and 30.03 Python CPU seconds excluding Node.
