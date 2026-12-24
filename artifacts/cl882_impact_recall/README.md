# CL882 · One shot revealed the change in paddle response

[Protocol](PROTOCOL.md) · [Optical observation](../../scripts/continual/impact_recall.py) · [Sequential prediction](../../scripts/continual/impact_recall_score.py) · [Results](results.json) · [Tests](../../tests/test_impact_recall.py)

**The camera distinguished both responses on all 24 paired launches. The update missed its prediction criterion.** On a new shot following a failed shot with the same response, mean absolute error fell from 1.58 to .32 m/s compared with a fixed coefficient. Reusing the previous outgoing speed got .34 m/s. On all repeat pairs that simpler method had slightly lower median error. Stop the latest-reading rule.

## What the learner saw

Repeat the 24 original CL880 openings from serve under both conditions, changing only near paddle damping at the cue. Reproduce camera and body history through the request, verify identical observations before impact, and check the recorded commands against CL880 measured joint positions and legal outcomes. All 48 impacts were readable. With the learned arm geometry, use [CL319](../../scripts/continual/contact_gain.py) to measure the jump in velocity along the face normal divided by the closing speed of paddle and ball. The measure is approximately one plus restitution for an ideal impact. It can also reflect tracking error, rotation and contact geometry.

| Response | Legal / 24 | Minimum ratio | Median | Maximum |
|---|---:|---:|---:|---:|
| Stock | 21 | 1.661 | 1.856 | 1.983 |
| Medium | 0 | 1.364 | 1.527 | 1.631 |

Winning alone is correlated with the setting here. Both movements failed on each of cards 10556, 5586 and 4732. The stock ratios were higher on all three. No threshold was learned or independently validated. These results describe a simulation with calibrated views. No real-arm evidence.

## Transfer to a different incoming shot

Use four histories of six different openings, each also in the opposite starting condition. Repeat each condition twice, switch and repeat, restore and repeat. Each observation is used once across the eight histories. No switch signals. Predict the outgoing normal speed given the current measured incoming speed and achieved paddle speed. Only then update from this shot's measured departure. This is a conditional prediction using a retrospectively detected impact. The movement is already over. Neither matched camera data from the other condition nor native velocities enter the proposed prediction. The opposite control alone reads the previous counterfactual observation.

| Mean absolute error in m/s | N | Latest | Fixed 1.90 | First retained | Last speed | Opposite |
|---|---:|---:|---:|---:|---:|---:|
| Start | 8 | .799 | .799 | .799 | .799 | .799 |
| Repeats | 24 | .334 | 1.022 | .672 | .393 | 1.472 |
| Repeat after a win | 11 | .353 | .365 | .562 | .457 | 1.222 |
| Repeat after a fault | 13 | .319 | 1.578 | .765 | .340 | 1.683 |
| First after switch | 8 | 1.503 | .852 | 1.499 | 1.489 | .268 |
| First after restoration | 8 | 1.541 | .935 | .277 | 1.537 | .306 |
| All | 48 | .808 | .942 | .765 | .834 | .965 |

Median absolute repeat errors were .269, 1.086, .335, .257 and 1.476 m/s in column order. The opposite-response control predicts the switch by construction. First-only benefits when the starting response returns. The latest rule was worse than fixed on stock across the schedule (.748 vs .251 m/s). Pair ordering warrants retaining the sensor for diagnosis. The outcomes do not demonstrate an improvement in control.

Run `python -m scripts.continual.native_batch impact_recall 0 1 2 3` then `python -m scripts.continual.impact_recall_score` with CL880 dependencies in a disposable checkout. Recorded CPU 104.96 s. Independent optical_lesson review suggested this contrast.
