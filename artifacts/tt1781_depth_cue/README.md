# Deep shots are visible before the stroke

Across nine rapid TT1366 panels, TT994 returned **1 of 11** earned balls bouncing at depth ≥1.10 m and **112 of 203** others. Depth explains ten of 101 missed follow-ups. Even perfect repair here would leave a large gap. These counts cover distinct follow-ups only, after the first legal arm shot in a point.

The public camera packet provides position and velocity. On descent, estimate the time until the ball center reaches 0.78 m under gravity, then extrapolate forward at its current speed. This scalar cue requires no simulated rollout. The adaptive version estimates the error from the last descending optical observation before a visible reversal. It updates a ridge fit between complete games. Actual bounce coordinates are reserved for scoring.

| Later 106 follow-ups from TT1605 through TT1745 | Deep identified | False alarms | Mean absolute depth error on seven deep shots |
|---|---:|---:|---:|
| First packet | 7/7 | 0 | 4.64 mm |
| First packet plus earlier frozen calibration | 7/7 | 0 | 6.25 mm |
| First packet plus ongoing calibration | 7/7 | 0 | 7.16 mm |
| Six controls later plus ongoing calibration | 5/7 | 0 | 8.54 mm |

The planned detection criterion at control six missed. The first packet gave at least eight controls before bounce. It flagged the one deep success as well. The cue was studied after seeing the failures, on archived shots. The earlier five panels include four deep shots of which the first packet identified three. Keep the simple first packet as a diagnostic.

## Does the cue tell the arm what to do?

[TT1780](../tt1780_depth_cuts/summary.json) restored onset and control-six states for all 24 original TT1745 follow-ups. Reference awards, touches and exit velocities matched at both times. [TT1782](../tt1782_route_depth/summary.json) replayed all 12 shots flagged by the simple cue across TT1741 and TT1780 practice sources, including two TT1391 examples. Disabling the early high branch left the player at 1/12. Forcing it gave 2/12. Finishing two controls earlier, later or waiting for rise on that branch gave 2, 1 and 2. Every rescue was on 13341. Two feedback refreshes initially failed a consistency check on the eighth approach. Four passes reproduced all final drive lengths and values. Optics remained fixed.

[TT1801](../tt1801_deep_elbow/README.md) found a single timing and shoulder plus elbow change that earned 3/7 on earlier rapid deep receipts vs 1/7 ordinary. On the four later TT1745 deep shots the same change and each individual component all scored zero. Of 126 changes, two worked on 8051 and none on the other three. [Transfer results](../tt1783_depth_transfer/summary.json).

## Whole strokes during practice

[TT1784](../tt1784_whole_stroke/protocol.json) trained complete two-stage reference movements on each TT1745 deep fault. Each condition received five batches of 24 proposals. After each batch, five elites steer the mean and covariance using actual awards, departure and approach distance. The warm condition replaced the first twelve proposals with five earlier TT1550 successes and their perturbations. Both conditions shared random draws. Each selected movement was tested on 16 separate parameter perturbations on that same arrival.

| Launch | Cold first success | Warm first success | Cold and warm jitter successes |
|---|---:|---:|---:|
| [8051](../tt1784_whole_stroke/run-0.json) | 13 | 13 | 16 and 16 |
| [8876](../tt1784_whole_stroke/run-1.json) | None | None | 0 and 0 |
| [10720](../tt1784_whole_stroke/run-2.json) | None | 46 | 0 and 13 |
| [14716](../tt1784_whole_stroke/run-3.json) | None | None | 0 and 0 |

Attempt 13 on 8051 was the first shared cold draw after the replacements. Only one additional shot was solved within 48 attempts. The median attempt to success is censored and two shots remained unsolved, short of the three-shot target. [TT1785](../tt1785_depth_native/summary.json) reissued the three winning programs through legal award in the full native arena. It verified the recorded prefix and onset joints, issued 32 joint rates derived from the selected program and public onset, then held reference. Largest departure discrepancy was 1.07e−11 m/s or less. This verifies training examples. The student has yet to select or generalize them in a fresh game.

[Capture](../../scripts/experimental/tt1780_depth_cuts.py) · [Cue](../../scripts/experimental/tt1781_depth_cue.py) · [Release](../../scripts/experimental/tt1782_route_depth.py) · [Transfer](../../scripts/experimental/tt1783_depth_transfer.py) · [Practice](../../scripts/experimental/tt1784_whole_stroke.py) · [Native check](../../scripts/experimental/tt1785_depth_native.py) · [Tests](../../tests/test_tt1781_depth_cue.py)

From the repository root, use the saved plans. Running practice rewrites its receipts, including CPU timings. Reissue the native check after practice.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1781_depth_cue run
.venv/bin/python -m scripts.experimental.tt1782_route_depth run 0
.venv/bin/python -m scripts.experimental.tt1783_depth_transfer run 0
for i in 0 1 2 3
do
    .venv/bin/python -m scripts.experimental.tt1784_whole_stroke run "$i"
done
.venv/bin/python -m scripts.experimental.tt1785_depth_native 0
```
