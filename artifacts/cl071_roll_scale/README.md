# CL071 · Wrist actions between and beyond the practiced angles

[Plan](PROTOCOL.md) · [Simulation](../../scripts/continual/roll_scale.py) · [Readout](../../scripts/continual/roll_scale_score.py) · [Results](results.json) · [Practice](../cl069_relative_action/README.md)

**The scaled correction passed both panels.** On shots actually earned on the stand it added 22 stable wins and displaced three relative to the uncorrected movement. It achieved 59 stable wins vs 53 with the earlier nearest action. Much of the benefit came from compensating twists outside the practiced range.

| Unfamiliar angles | Later TT2052 | Earned stand |
|---|---:|---:|
| Shot and angle combinations | 220 | 164 |
| Unchanged | 90 / 64 | 51 / 40 |
| Recall nearest action | 122 / 85 | 66 / 53 |
| Scaled action | 131 / 88 | 73 / 59 |
| Reverse scaled action | 48 / 36 | 29 / 20 |
| Supplied exact correction | 130 / 90 | 72 / 59 |
| Any of seven in hindsight | 153 / 119 | 84 / 69 |

Counts are legal / stable. Stability requires the same win after both ±1 mm initial ball shifts. The 55 later arrivals and 41 earned stand arrivals have separate launch IDs from each other and from the 87 earlier approaches used in CL069. Each historical shot was replayed once per assembly with all seven actions for evaluation. There are 96 distinct shots. The arm cannot change a subsequent input here. These are development replays and provide no new streaks.

## How the player inferred the correction

Each of three image groups has a preferred wrist action learned from 261 earlier chosen table actions and outcomes on the clamp. The simple model estimates how the blade silhouette changes along two directions, one associated with the preferred action and one with the [paired grip change](../cl068_paired_grip/README.md). At the new onset the arm reads one rendered wrist RGB image and solves for the two coefficients. The action coefficient, rounded to .06 rad increments up to ±.18, changes the TT2051 joint reference. It reads neither assembly angle nor grip length. The arm used the original external camera track for the ball. Only the nominal viewing direction of the compact passive wrist was tested.

Earlier physical twist was zero or ±.12 rad and blade offset was 92 mm with a second rendering at 104 mm. The test used the lower stand and 98 mm offset. For ±.06 and ±.18 rad, the prediction matched the exact geometric correction on 171/220 later and 137/164 earned combinations. On later inputs it gained 36 and displaced 12 stable wins. On neutral it displaced one of 21 stable later wins and kept all 15 stable earned wins.

| Stable wins by angle | Later inside | Later outside | Earned inside | Earned outside |
|---|---:|---:|---:|---:|
| Unchanged | 42 | 22 | 27 | 13 |
| Recall nearest | 45 | 40 | 26 | 27 |
| Scaled | 43 | 45 | 30 | 29 |
| Exact | 43 | 47 | 30 | 29 |

On the smaller twists, nearest beat scaled by two on the later panel. Exact alignment can also lose to another movement. The correction preserved most of the original performance through an equipment change. It cannot resolve the broader problem of missing the ball entirely. All 480 masks were valid and no initial nonadjacent clearance failed. Timing was 176.69 CPU seconds for 5,690 native trials and 1.69 for scoring. Multiple workers initially shared a CPU because the historical worker binds itself to core zero in stand setup. For parallel regeneration, set individual process affinities after that setup returns.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional recapture changes timing metadata
# for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.roll_scale "$i" & done
# wait
# .venv/bin/python -m scripts.continual.roll_scale 4
.venv/bin/python -m scripts.continual.roll_scale_score
.venv/bin/python -m pytest -q tests/test_roll_scale.py
```
