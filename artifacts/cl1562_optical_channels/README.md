# CL1562 · A single camera lesson can help and hurt through different parts of a movement

**A failure on 13793 helped recover a nominal return on 4099, then cost a stable return on 4398.** Both later camera estimates got worse when that lesson was included. The positive effect came through which movements were retrieved. The negative effect came through how they were timed. This example challenges the use of camera accuracy alone to assign motor credit.

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/optical_channels.py) · [Matched native trials](../../scripts/continual/optical_channels_native.py) · [Scoring](../../scripts/continual/optical_channels_score.py) · [Data](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_optical_channels.py)

## What actually changed

The [CL1559](../cl1559_crossing_cause/README.md) scalar gain changes two inputs. First, the revised six-coordinate forecast selects and weights the nearby demonstrations. Second, the forecast time stretches those demonstrations before averaging. We can exchange these inputs independently while keeping the first four commands and the original reconciliation procedure. Lookup still receives the full revised forecast, including time. The distinction concerns **where the input acts**.

On the known eighth shot of 5203, changing the gain from .61120 to 1.00765 at **either** input alone recovered all three heights. Keeping both inputs low gave three faults. Applying both high gains gave three legal returns. All four nominal branches contacted the ball. The later CL1552 edit stayed off. The two unchanged corners reproduced CL1559 exactly.

## Does the same explanation transfer?

Rebuild all 281 historical camera decisions and commands across 72 disjoint starts of [CL510](../cl510_rolling_cuts/README.md) and [CL586](../cl586_paired_rosters/README.md), including replacement feeds. All 281 had readable later labels. Only the 22 short histories below could use the gain. Each cell counts nominal legal / legal at nominal and both ±1 mm. Each isolated decision uses its original prefix and optical record. No hypothetical win changes the next arrival.

| Revision | CL486, 7 | CL488, 10 | CL523, 5 |
|---|---:|---:|---:|
| None | 1 / 1 | 2 / 2 | 1 / 1 |
| Timing only | 5 / 2 | 4 / 4 | 2 / 2 |
| Lookup only | 2 / 2 | 3 / 3 | 1 / 1 |
| Historical rolling gain | 6 / 5 | 5 / 4 | 2 / 2 |
| Fixed unit gain | 6 / 5 | 5 / 4 | 2 / 2 |
| Frozen CL486 final gain .95474 | — | 7 / 7 | 2 / 1 |
| Omit most influential earlier lesson | 5 / 5 | 5 / 5 | 2 / 2 |
| Separate position and time fits | 5 / 5 | 4 / 3 | 2 / 1 |

Rolling rescued seven nominal no-revision faults at all three heights. **Timing alone kept three of those seven and lookup alone kept one.** Both kept the same one on 6155, so four required the combination for stability. The preregistered majority test for timing failed. The split fit also failed. It lost a nominal return on each of CL486 and CL488, including the first eligible CL486 decision. The original scalar and unit tied on each panel, but switching to unit lost two nominal strokes on CL488 and gained two others. On the third shots of both 4099 and 6155 the unit gain predicted the later optics more closely and turned stable wins into nominal faults.

## A single lesson with opposite effects

Before each short history, select the earlier write whose deletion makes the largest absolute change in the stored gain. This diagnostic uses only preceding observations. For the following two recipients the same fifth, failed stroke of 13793 was selected. Hold every intervening historical write fixed. Counts below are legal bits in nominal / −1 mm / +1 mm order.

| Recipient | Omit | Restore timing only | Restore lookup only | Restore both | Optical error, omit → both |
|---|---|---|---|---|---:|
| 4099, stroke 7 | 011 | 001 | 111 | 101 | .456 → 1.644 |
| 4398, stroke 3 | 111 | 010 | 111 | 010 | 2.562 → 3.092 |

Error is the Euclidean norm in the original .03 m, .03 m and .01 s units against the historical later camera estimate. The first change recovers the nominal shot alone. The second displaces a stable win. Across all 22, restoring the selected lesson gave two nominal saves, one nominal loss, zero stable rescues of nominal faults and one stable loss. Success or failure of a prior action does not identify the sign of its contribution to a later movement.

Across matched nominal windows, the rolling correction increased total absolute rate changes from 72.78 to 89.67 and measured joint increment changes from 9.28 to 10.34 radians. Measured travel was 58.74 vs 58.59 radians. These five-joint sums stop at each matched set's shortest valid window. They exclude recovery and noise after stopping. All 651 native branches had independent command replay. This development diagnostic provides no new game score, generalization or hardware result. Timing, setup and the original movement bank remain assisted.

## Reproduction

Use the repository root and a disposable checkout with these generated data and result files absent. The native run used 39.89 CPU seconds after import, 47.88 including import. Scoring used .22 including import. Two setup attempts cost 34.80 more. One revealed a rounding difference in the order of summing the ridge denominator, the other a nested archive field. Both were fixed before scoring. Tests used 1.22.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.optical_channels_native
taskset -c 3 .venv/bin/python -m scripts.continual.optical_channels_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_optical_channels.py
```
