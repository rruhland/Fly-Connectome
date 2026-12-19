# CL628 · Does learning from encoder feedback improve a first drop?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/drop_feedback.py) · [Audit](../../scripts/continual/drop_feedback_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_feedback.py)

The [CL627](../cl627_drive_drop/README.md) controller gained 22 flights across four simulated drops in an exploratory comparison when estimating a new motor response from scratch. We tried to reproduce that gain on four new combined changes. Each rig has one calibrated external and one gripper RGB camera, each at 30 Hz. A and B use the first rig, C and D the second. See the [settings](../../scripts/continual/drop_feedback.py) for the release, tool mass, damping, delay, camera geometry, drag, friction and actuator changes.

All moving arms start with the same table experience and no bounce practice. The [CL603](../cl603_range_cross/README.md) skill updates its joint inverse throughout, with a surveyed paddle, initially favorable posture, assumed near-rest release, projection and extra lateral steering. There is no supplied bounce target. Only the extra response estimator varies. It starts uniformly and updates at each write from its own requests and delayed encoder readings. Scrambled moves each joint's likelihood to its neighbor before updating. The simulated interface alone applies the hidden gains and limits writes to eight counts per axis.

| Consecutive qualifying flights | A | B | C | D | Total | Mean early count error |
|---|---:|---:|---:|---:|---:|---:|
| Changed drive, adaptive | 9 | 10 | 8 | 15 | 42 | .179 |
| Changed drive, fixed | 4 | 11 | 7 | 15 | 37 | .246 |
| Changed drive, scrambled | 11 | 11 | 4 | 15 | 41 | .338 |
| Ordinary drive, adaptive | 10 | 9 | 8 | 14 | 41 | .004 |
| Ordinary drive, fixed | 9 | 9 | 8 | 14 | 40 | 0 |
| Stationary after alignment | 2 | 2 | 2 | 2 | 8 | — |

All three changed-drive D runs reached the six-second cutoff. Error measures how closely applied increments matched each controller's desired increments across 12 writes from first motion. Compared with fixed, all five extra flights disappear when A is removed. Compared with scrambled, the adaptive controller loses three on the first rig and gains four on the second. Ordinary retention passes on this small panel. **Retire the estimator.** Correctly associating sensory evidence improved pooled delivery error. The behavioral benefit did not replicate. The active skill beat stationary on every drop even with fixed drive compensation. This comparison cannot distinguish table learning from inherited design choices.

Reissue masked current write-time encoders and checked the common histories up to divergence. The first movement command came on tick 10 in each adaptive changed case. The estimator changed requested increments relative to fixed at ticks 14, 28, 24 and 18, all **after** first contact at 215–223 ms. Actual applied commands diverged at 14, 36, 24 and 18. Only B and C had detectable encoder separation from stationary before impact, by 39.58 and 35.42 ms. Neither calibration nor real-time safety follows from flight counts.

Changed adaptive motor p99 ranged from 5.96 to 13.00 ms in this concurrent simulation. Of 534 even-tick motor calls, three exceeded 16.67 ms and one reached 37.54 ms. The rendering-inclusive loop missed the 60 Hz deadline on all 1,068 ticks. No modeled stop for changed adaptive. Track expiry stopped stationary A at tick 60 and both ordinary B cases at tick 254. No hardware access. Keep [physical preflight](../so101_first_drop/REAL_TRIAL.md) separate.

With the CL524 local simulation settings and profile, run `python -m scripts.continual.native_batch drop_feedback 0 1 2 3`, then `python -m scripts.continual.drop_feedback_score`. An early audit encountered a pending worker file. The complete audit ran after all workers exited. Primary implementation and verification. Recorded CPU time 728.56 s.
