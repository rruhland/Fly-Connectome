# Two extra returns, no median improvement

The new player preserved every opening and every win at the first matched stroke change. It used the specialist five times, earning two new returns. The complete games gained one each against the early and mixed pressure partners. Neither gain survived the next shot. [TT1400](../tt1400_mixed_block/README.md) had lost five returns when the block took every eligible shot against the reactive spin partner. The earlier-memory rule restored those five and left that partner's original scores unchanged.

| Partner | Prior → protected | Median both | Partner replies | Multiple large changes returned | Consecutive multiple changes returned |
|---|---:|---:|---:|---:|---:|
| [TT1366](1366/summary.json) | 25 → 25 | 2 | 25/25 | 8/18 | 2/7 |
| [TT1189](1189/summary.json) | 20 → 21 | 1 | 20/21 | 5/12 | 1/4 |
| [TT1251](1251/summary.json) | 36 → 37 | 3 | 37/37 | 11/22 | 2/7 |

All three historical panels had zero immediate losses. The early partner missed its 99% reply criterion, as it did with the incumbent at 19/20. The [overall gate](summary.json) therefore failed. These tests reuse openings and the aggregate 83 versus 81 measures total legal returns across those runs. Standard TT478 qualification remains separate.

The [audit](../../scripts/experimental/tt1404_protected_audit.py) recomputes the votes from camera and body records and checks each new branch from its first differing control. Reissue reproduced 12,723 native commands and 233 racket contacts. Each start ends on a real arm fault. Opponent errors preserve the count and the serve adds zero. Actor and grader run in simulation with the original assembly.

For a replay from the stored games use the project environment.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
for panel in 1366 1189 1251
do
  .venv/bin/python -m scripts.experimental.tt1404_protected_audit run "$panel"
done
.venv/bin/python -m scripts.experimental.tt1404_protected_audit report
```
