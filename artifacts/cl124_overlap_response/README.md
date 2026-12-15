# CL124 · Does a different racket require a different response?

[Plan](PROTOCOL.md) · [Scorer](../../scripts/continual/overlap_response.py) · [Choices and outcomes](results.json) · [Source trials](../cl046_load_response/README.md)

**No rapid arrival required a different action across the two loads to reach the paired hindsight ceiling.** Where both loads had a paired win available, at least one of five actions won on both. The same holds when scoring nominal returns separately. This compares achievable totals. An imperfect selector might still benefit from recognizing the load.

Each cell gives legal / paired returns over 61 rapid approaches repeated under two loads. Paired requires winning the nominal shot and both ±1 mm perturbations. Maxima for each metric are separate. The two fixtures share arrivals.

| Policy | Stand 115 and 85 g | Clamp 115 and 160 g |
|---|---:|---:|
| Hindsight by arrival and load | 80 / 72 | 36 / 22 |
| Hindsight by arrival, same action across loads | 80 / 72 | 36 / 22 |
| Best constant wrist offset by fixture | 76 / 67 | 29 / 19 |
| Unchanged | 73 / 63 | 28 / 15 |
| Delay | 75 / 65 | 27 / 16 |
| Inferred from recent responses | 74 / 64 | 27 / 18 |
| Previous response alone | 73 / 65 | 26 / 17 |
| Supplied load | 74 / 63 | 28 / 19 |
| Frozen pooled | 74 / 63 | 28 / 19 |
| Cold greedy | 73 / 63 | 28 / 16 |

The [CL047](../cl047_load_memory/README.md) orders switch at launch boundaries and revisit the initial load on other inputs. Initial pose and ordinary commands match across loads. Choose from the 16 nearest prior TT2052 approaches by posture, reference, timing and ordinary intended increments. After each selected stroke update the context estimate using the difference in one-step errors from two frozen [CL121](../cl121_local_gain/README.md) practice banks. Current-stroke readings cannot influence that choice.

Before the stroke, inference was correct on 69/120 non-ties on the stand and 74/120 on the clamp, with two initial ties each. Clamp recognition split 47/60 versus 27/60 across orders. Compared with pooling, inference gained one paired return on the stand and displaced none, gaining one and displacing two on the clamp. On the first five per block the two policies tied at 18/30 and 2/30 respectively. On revisit inference scored 17 versus 17 and 3 versus 4.

Stop load recognition for these five actions. The archive changes mass at stroke onset and bypasses recovery. These repeated, isolated shots cannot demonstrate retention in games. No new simulations. Scoring cost 2.01 CPU seconds after imports.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.overlap_response
.venv/bin/python -m pytest -q tests/test_overlap_response.py
```
