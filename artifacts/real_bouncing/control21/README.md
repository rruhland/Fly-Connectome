# Control 21 · Learned response to verified steering changes

[Protocol](PROTOCOL.md) · [Learner](../../../scripts/continual/bounce_steering.py)
· [Probe driver](../../../scripts/bouncing/steering_score.py)
· [Steering test](../../../scripts/bouncing/center_score.py)
· [Evaluator](../../../scripts/bouncing/steering_audit.py)

Small changes to the CL694 steering signal had measurable effects on
the simulated paddle and the next descent. Deciding when to use them
was harder. Online steering produced one more rise than fresh PAN
and one fewer than the reversed correction. Leave this version out of
the live controller and retain the unused confirmation seeds.

## Intervention

[Body 13](../body13/README.md) found that a predictor with old commands
performed about as well as one with current commands. Here a randomized
direction changes the transverse velocity cue by 0.04 m/s before it
passes through the table-trained inverse. The change is projected
perpendicular to the initial tool axis. Each revised arrival estimate
uses the same intervention for that approach. The first predicted
approach often arrives too late, and ineligible flights stay under PAN.

For every completed observation, the learner receives a target change
verified by Sandbox, a later encoder reading and an optical descent
relative to the moving blade. The assigned cue is an experimental input.
It cannot supply the measured response. No teacher, trajectory search,
backpropagation or simulated contact label is used for steering.

| Random stream | Eligible turns | Matched returns | Qualified rises |
| --- | ---: | ---: | ---: |
| [0](probe-0.json) | 51 | 44 | 53 |
| [1](probe-1.json) | 37 | 31 | 43 |
| [2](probe-2.json) | 37 | 31 | 44 |
| [3](probe-3.json) | 45 | 40 | 48 |

The [ridge fit](response.json) uses both horizontal directions, with
separate intercepts and shared slopes for offset, incoming velocity,
initial tilt and intervention. A unit intervention changed the lateral
component of the issued normal by −0.00927, measured normal by −0.00918
and next descending ball offset by −9.03 mm in its assigned direction.
Median predicted lead for matched turns was 140 ms. Omitting each
release in turn gave displacement responses from −9.39 to −8.31 mm.
None of 1,000 within-release permutations matched the magnitude on
any of the three outputs. The fractions with one added to numerator
and denominator are 0.001. Observations within one release are
dependent and 24 interventions lacked matched labels. Treat this as
evidence of directional influence on visible returns in development.

## Closed loop

Use the learned response to correct half the predicted excess beyond
35 mm from center, up to one intervention. Keep the update only with
agreement on the signs of all three fitted responses. The same fit
gets new rows after each verified return, across all four drops in a
panel. The motor inverse learns within each drop. Carry and both also
retain that inverse across drops. Fixed freezes only the steering fit.
Location uses the incoming offset without predicted drift and holds
the intervention slope fixed. Reverse changes the sign of the online
correction. Each controller sees its own camera stream and feedback.

| Method | [Mixed](screen/mixed.json) | [Loaded](screen/load.json) | Total | Early | 12–20 cm | Height MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh PAN | 62 | 32 | 94 | 30 | 66 | 33.37 |
| Carry PAN | 52 | 35 | 87 | 29 | 53 | 37.48 |
| Online steering | 62 | 33 | 95 | 31 | 68 | 32.30 |
| Both memories | 48 | 37 | 85 | 30 | 46 | 44.17 |
| Fixed steering | 62 | 33 | 95 | 31 | 65 | 33.94 |
| Location | 62 | 31 | 93 | 31 | 63 | 34.37 |
| Reverse | 63 | 33 | 96 | 31 | 68 | 31.24 |

Both PAN baselines reproduced the [Control 20](../control20/README.md)
rise sequences exactly. Online steering applied five changes on 84
eligible approaches, with 73 labeled outcomes. Four of eight issued
sequences changed, first at exchange 29, counting from zero including
the held prefix. One win and seven ties vs fresh leave zero gain after
removing the best win. The win was 17301 where reverse also gained one.

## First correction on matched approaches

All fresh, online and reversed results reproduced before reissuing
their commands through the evaluator. Entries below are distances
from the blade center in mm on the first subsequent downward crossing
at 50 mm clearance, matched to the predicted contact within 45 ms.
No evaluator output influenced the commands.

| Release | Fresh | Online | Reverse |
| --- | ---: | ---: | ---: |
| [14001](audit/mixed.json) | 10.01 | 17.00 | 22.33 |
| 14004 | 34.91 | 32.67 | 35.99 |
| [17301](audit/load.json) | 44.88 | 42.21 | 45.57 |
| 17304 | No match | No match | No match |

On 14001 the fresh descent projected −6.14 mm along the direction the
learner predicted would need canceling. Following that prediction
increased radial error. On 14004 and 17301 it reduced radial error.
See [Control 22](../control22/README.md) for the separate test of
continuous corrections on the same development trajectories.

Run in the [Windows simulation environment](../vision09/README.md).

```powershell
python -m scripts.bouncing.steering_score 0 1 2 3
python -m scripts.bouncing.steering_score
python -m scripts.bouncing.center_score mixed load
python -m scripts.bouncing.steering_audit mixed load
python -m pytest -q tests/test_bounce_steering.py
```
