# CL875 · The gain depended on one streak

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/plain_update.py) · [Public reissue](../../scripts/continual/plain_update_replay.py) · [Score](../../scripts/continual/plain_update_score.py) · [Results](results.json) · [Checks](../../tests/test_plain_update.py)

**Stop the confidence transfer rule.** On the remaining eight development openings, the [CL874](../cl874_precision_return/README.md) uniform rule gained three legal returns over ordinary updating, two over frozen and five over the fixed alternative. Removing start three left deficits of six, seven and two. Fewer immediate failures than frozen, but one loss of eight returns on the first start.

| Update | Complete scores | Total | Median | Zeros | Opening turns | Whole turns / moving s |
|---|---|---:|---:|---:|---:|---:|
| Uniform from bouncing | 2 3 11 1 1 0 2 2 | 22 | 2 | 1 | 14 | 25.29 |
| Fixed | 2 5 4 2 0 1 2 1 | 17 | 2 | 1 | 20 | 24.43 |
| Original | 8 3 2 1 0 0 4 1 | 19 | 1.5 | 2 | 14 | 24.55 |
| Frozen | 10 3 2 2 0 0 1 2 | 20 | 2 | 2 | 15 | 26.25 |

All started with identical predictions and first command. Fixed adds 0.5 for each of four body features at each horizon, approximating the previous trace by design without reading bounce measurements for the update. Uniform spreads the observed amount for each horizon evenly over the same four features. Relative to ordinary updating, uniform lost on starts one and seven, gaining on three, five and eight. Fixed lost on one and seven, gaining on two, three, four and six. Its opening reversals exceeded the limit of 16.

## What changes when the learner updates?

During reissue compare each command with the initial inverse using the same current target and actual history. This is a local sensitivity check. Actual trajectories under frozen predictions diverge. The short horizons are one and two steps, the other active horizons are three and four.

| Update | One-step identity | Two-step identity | Short share of absolute action change |
|---|---:|---:|---:|
| Uniform | 4389 / 5240 | 4229 / 5090 | 40.7% |
| Fixed | 3915 / 4575 | 3780 / 4450 | 38.0% |
| Original | 4194 / 4975 | 4049 / 4840 | 37.7% |

The next reference increment at one step, or the total increment minus the last proposal at two steps, often recovers the proposed action without using any encoder. This held to numerical tolerance on all the earlier desk labels in CL859. [CL876](../cl876_bound_labels/PROTOCOL.md) investigates why some table labels differ. Short horizons account for a minority of absolute command change.

Eight new opening cards relative to CL873–874, shared local continuation numbering, reused CL624 allocation and the same forecast, stroke bank, direction and recovery assistance. The opponent returned all 78 legal shots. Independent command reissue, native events, placements, prior experience counts and complete arm failures verified. Recorded CPU 358.78 s. No physical, autonomous skill or qualification claim.

Run in a disposable copy with CL874 dependencies. The replay entry point adds the conditional action checks.

```sh
python -m scripts.continual.native_batch plain_update 0 1 2 3
python -m scripts.continual.native_batch plain_update_replay 4 5 6 7
python -m scripts.continual.plain_update_score
python -m pytest -q tests/test_plain_update.py
```
