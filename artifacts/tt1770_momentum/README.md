# Learning the timing and size of the elbow release

**Keep the incumbent.** Against the same 39 historical fast wings, learned corrections and the simpler TT1702 release each earned 16 returns with refreshed encoder feedback. Both preserved the 14 original wins. They saved different faults. The learned movement saved 4030 and 15447, while the simpler release saved 10209 and 7346. The learned policy fell short of its target of two additional wins over release.

| Physical reissue | Incumbent | TT1702 release | Learned |
|---|---:|---:|---:|
| [Keep subsequent commands fixed](../tt1772_momentum_transfer/summary.json) | 14 | 17 | 17 |
| [Refresh feedback and readout](../tt1773_momentum_refresh/summary.json) | 14 | 16 | 16 |

The fixed-command comparison also earned 17 with the mean correction and 17 with the learned difference reversed around release. Shuffling award histories earned 14. The refreshed test used TT1740 to recompute the control-ten drive from the changed arm. Both tests kept the original camera readings. The 39 strokes came from TT1543, TT1605, TT1652 and TT1703. Their launch IDs and physical releases were separate from training, and previous work had inspected those panels. These checks measure isolated returns and cannot establish a live streak score.

## How it learns

[Practice](../../scripts/experimental/tt1771_momentum_practice.py) used the 46 fast wings among the first 122 TT1700 approaches. On each, the training referee reissued the ordinary stroke, the simple release and 32 pairs of equal and opposite perturbations around release. The six dimensions control elbow release, braking, earlier tuck, shoulder, wrist bend and reflected wrist roll. A pair with differing awards contributes the displacement of the winning member. Divide the summed displacements by the number of differing pairs plus four. [Weighted ridge regression](../../scripts/experimental/tt1772_momentum_transfer.py) learns this displacement from optical, joint and reference readings. The deployed correction uses fixed weights. The rest of the controller retains its ordinary ongoing updates.

The 66 attempts together found a legal return on 25 of 46 shots. For projected lateral distance below 30 cm, they covered 16/19 compared with 13/19 for release. At 30 cm or more they covered 9/27 compared with 5/27 for release. That difference motivated the secondary inner-only comparison after practice.

## Calling the prototype

Load [Policy](../../scripts/experimental/tt1770_momentum.py) once with `Policy.load()` from the repository root. For an earned reply, call `edit(ticks[:7])` at control six. Each public tick contains `x`, `q` and `ref`. Add row `j-6` to the five ordinary normalized joint rates at controls 6 through 37, clip to ±0.8 and hold the gripper. Missing decision optics and shots outside the TT1405 fast wing definition give zero changes. No search or alternative command evaluation occurs in the player.

The [practice plan](protocol.json), [paired data](practice.npz), [weights](policy.npz) and [feedback replay](../../scripts/experimental/tt1773_momentum_refresh.py) accompany [three tests](../../tests/test_tt1770_momentum.py). To rebuild in a separate checkout with new TT1770, TT1772 and TT1773 output directories absent, use CPU 1 and the existing upstream receipts.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1771_momentum_practice design
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1771_momentum_practice practice
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1772_momentum_transfer train
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1772_momentum_transfer grade
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1773_momentum_refresh
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1770_momentum.py
```
