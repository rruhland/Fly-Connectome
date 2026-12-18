# CL571 · Correcting a return from a later height estimate

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/height_slope.py) · [Verifier](../../scripts/continual/height_slope_score.py) · [Evidence](results.json) · [Tests](../../tests/test_passive_loss.py)

Independent archive analysis by arrival_observability identified a timing difference. Primary implemented and tested it. On 92 CL486 occasions with a CL514 crossing reference, the median absolute error in mm was 16.31 at the cue, 16.88 in the revised plan, 20.06 at the CL515 reversal trigger and 3.05 one tick later. The last estimate still had a 774 mm worst error. Case 4761 lacked a reference. All 93 contributed to the movement comparison. The retrospective early control used the availability check for the next tick, which passed throughout.

Use local ridge regression over the 32 closest aligned demonstrations to estimate the partial derivative of the five joint rates with respect to height. Spread missed displacement over half the remaining movement. Verify unchanged command prefixes. No crossing reference entered the motor.

| Native branches | Touch | Legal | Legal across three heights |
|---|---:|---:|---:|
| CL486 rolling | 88 | 69 | 64 |
| Height derivative | 88 | 66 | 57 |
| Reversed | 81 | 57 | 52 |
| At trigger | 80 | 61 | 58 |
| Full recall | 87 | 66 | 56 |
| Six ticks later | 89 | 68 | 59 |

Two saves displaced five legal returns. The halves were +1 and −4 with no net opening change. Replaying the same issued commands under a height perturbation tests movement robustness only. Reject the mechanism before live games. These are assisted historical decisions and cannot estimate a fresh median.

Use CL524 settings and run `python -m scripts.continual.native_batch height_slope 0 1 2 3` then `python -m scripts.continual.height_slope_score`. Recorded CPU seconds including verification were 69.38.
