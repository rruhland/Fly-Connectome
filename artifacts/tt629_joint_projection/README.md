# Fitting a shared motion to sets of acceptable trajectories

**The extra assignment step did not help.** Each learner rescued four of eight failures and retained seven of eight paid shots. The single-target pupil earned ten of the following returns compared with seven for joint assignment. The joint pupil missed both its comparative and next-return thresholds.

| Approach | Current legal | Repaired | Lost | Answered | Following legal |
|---|---:|---:|---:|---:|---:|
| Archived TT553 | 8 | 0 | 0 | 8 | 8/8 |
| Closest single target | 11 | 4 | 1 | 11 | 10/11 |
| Joint assignment | 11 | 4 | 1 | 11 | 7/11 |

From 1,210 earlier TT476 returns fit a local affine prediction of fifteen joint references, relative to the public encoders five controls after the initial cue. A kernel ridge fit adds a correction from 56 TT628 pupil approaches. Three failed approaches lacked an acceptable target. The single-target control chooses the accepted motion closest to the pupil's original reference trajectory at each training state. The joint fit alternates between minimizing regression error and projecting predictions onto each set of accepted movements. Each projection chooses a complete movement. Only one target changed before convergence. The median maximum difference between the two reference forecasts on the held approaches was 0.0112 radians.

Each player predicts once at the cue plus five. It tracks the predicted references with actuator limits, mixed equally with current TT553 joint rates, ending early on visible exit. Test on all 16 reserved TT565 arrivals without a teacher, grade the actual reply and give the following return to TT553. Two different continuation draws used the same launch 15252. The sixteen incoming fingerprints and original streak assignments are all distinct. All ten changed current outcomes passed signed native replay and clearance, 2,267 commands in total. Training used 4.7 CPU seconds, held tests 78.1 CPU seconds.

The single-target mechanism merits a separate historical comparison. This is an exploratory choice based on observing the subsequent returns, subject to a new full-game test.

[Protocol and projection](protocol.json) · [Results](summary.json) · [Signed audit](signed.json) · [Fit and controller](../../scripts/experimental/tt629_joint_projection.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt629_joint_projection "$i" & done
wait
python -m scripts.experimental.tt629_report
python -m scripts.experimental.tt629_signed
```
