# Learn from each movement, then practice between drops

**Keep the CL1992 comparison.** Practicing on the latest inferred body changed the next command and reduced measured jerk, but neither step size gained a pair. This small paired simulation pilot reused [CL2019](../cl2019_receipt_court/README.md). Initialization and first movements match exactly across roles. No physical transfer claim.

The private training loop fits a signed response from the previous 59 simulated exchanges, using actual issued references and rounded encoder positions available by the 60th control read. No subsequent position or ground truth is used. The fit starts from table experience. Practice uses the earlier rebound estimate with randomized synthetic releases and candidate joint feedback coefficients learned at neighboring speeds, timings and contact levels. Twelve common releases per comparison, nine motor settings, including the current weights. The next actual attempt gets just the resulting three-axis rate weights and its own public readings. This is **training between attempts**, with no search during the flight. The table prior supplies a model of movement. Bounce practice already supplied the controller and this experiment cannot demonstrate zero-shot transfer.

| Later 72 offers | Returns | Openings | Pairs | Triples | Returns at 50 mm | Measured jerk / speed | Fast turns / s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 75 | 50 | 18 | 4 | 67 | 417 | 3.24 |
| CL1992 side | 79 | 56 | 18 | 4 | 70 | 393 | 3.15 |
| Rehearse on table prior only | 77 | 52 | 17 | 5 | 69 | 351 | 3.43 |
| Inferred arm, half change | 80 | 57 | 17 | 5 | 76 | 375 | 2.98 |
| Inferred arm, full change | 78 | 56 | 17 | 3 | 72 | 353 | 2.91 |

The half change altered 55 of 72 later trajectories and gained an opening and a triple while losing a pair. Full gained two pairs and lost three. Half-change totals on nominal, earlier and later response were 26, 24, 30 vs 26, 24, 29. Eight setups, three early responses each, four offers with memory. Both choices failed the continuation test. Practice median 87 ms CPU and p95 127 ms including skipped updates. Worst measured policy call across roles was 59.5 ms. No deadline guarantee. Aggregate cost about 35.2 CPU seconds. These detections are projections. No image-only release authority follows from them.

The table prior and estimated simulation use their own clock conventions. The apparent optical response is an estimate with errors. Probe sufficient separation from the rising blade and the ability to regain travel before the following hit. A best synthetic candidate may be little better than its starting point.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/receipt_rehearsal.py) · [Tests](../../tests/test_receipt_rehearsal.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.receipt_rehearsal_panel
taskset -c 0 .venv/bin/python -m scripts.continual.receipt_rehearsal_score
.venv/bin/python -m pytest -q tests/test_receipt_rehearsal.py
```
