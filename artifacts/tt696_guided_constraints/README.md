# Teach only the direction needed for a repair

**The policy recovered from a bad first update but missed the practice threshold.** It returned 524 of 620 at the end, 14 more than it started with. The minimum was 20 additional returns, so no separate-game trial was opened.

| Direct learner in rehearsal | Legal | Gains | Losses | Good setups |
|---|---:|---:|---:|---:|
| TT655 | 510 | 0 | 0 | 338 |
| First update | 456 | 34 | 88 | 196 |
| Second update | 543 | 45 | 12 | 310 |
| Third update | 524 | 48 | 34 | 301 |
| Same lessons, full vector fit | 520 | 32 | 22 | 272 |

On every failed attempt, try to restore a previously successful movement at that observation. If none exists, sample six opposite pairs from the local motor covariance around the current policy. Try three shorter changes toward the closest successful movement. Fit a constraint on just the component along that correction, asking for 90% of the distance to the successful movement. The fit uses a regularized squared hinge objective, solved in the dual by nonnegative least squares. At execution, a kernel on the current public optical packet, joint angles, recent increments and tracking lag directly adjusts TT655's ten feedback drives.

[Guided policy search](https://github.com/cbfinn/gps/blob/master/python/gps/algorithm/algorithm_mdgps.py#L36-L100) motivated alternating local and shared policy updates. Here each of three rounds rechecks the new policy against every previous arrival. Failures generate fresh repair attempts and earlier constraints remain in memory. The full-vector control fits the same steps toward the same targets. Neither rule has an explicit cost for all the original successes before losing them. The initial 62 repairs led to 88 spoiled successes. The second update recovered 80 of those 88. The preassigned last update protected fewer, so the intermediate count cannot be treated as the final score.

All 7,331 trials used the isolated nominal model on TT678 observations. The 233 constraints include multiple corrections on individual examples. In 587 cases some movement worked during practice. Fitting took 0.06 CPU seconds, compared with 170.7 CPU seconds for rehearsal and final comparisons. These repeated observations do not measure generalization or online play.

[Protocol](protocol.json) · [Results](summary.json) · [Model](policy.npz) · [Implementation](../../scripts/experimental/tt696_guided_constraints.py)

```bash
python -m scripts.experimental.tt696_guided_constraints design
python -m scripts.experimental.tt696_guided_constraints run
```
