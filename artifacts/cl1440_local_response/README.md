# CL1440 · A local response learned from individual joint transitions

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/affine_history.py) · [Replay](../../scripts/continual/affine_history_score.py) · [Tests](../../tests/test_affine_history.py) · [Results](results.json)

**Retained prediction improved on all three returns. Evidence of beneficial sharing failed.** The local fit beat [CL1354 recall](../cl1354_infer_body/README.md) across all three return blocks on average and during the first five steps from the first nonzero request on every return movement. The prespecified screen for further control work failed on the first five table readings, all during the initial wait. The very first Desk activation also exposed a severe transfer cost. Keep the existing players.

## What changed

A single archive starts empty. On each encoder receipt, add the completed transition, then estimate how each joint will respond to the new request. Near examples set the local mean. A ridge fit to the surrounding examples estimates how to adjust that mean when the request, recent movement or tracking error differs. Weights also reflect opening direction and elapsed time per completed interval. Before one interval, clock similarity is neutral. The model has no labels, candidate experts or learned table prior. Reference and encoder origins are separate, so the gap is relative to activation and cannot measure the absolute starting offset. This implementation caps storage at 2,048 transitions and scans it for each query.

Use the four [CL1430 histories](../cl1430_motor_evidence/README.md) at native rates. Each sees three table openings, four simulated drops, Desk 65 recordings 41–50, then three more openings, four more drops and recordings 51–58. The four histories reuse **the same eight recorded revisits**. All actions stay fixed. Errors are mean absolute degrees per joint for the next measured increment, averaging transitions within history and then histories equally. The first-five measurements give each movement equal weight.

| Return | Local | CL1354 rerun | CL1437 matched | Uniform | Zero slopes | Reset | Isolated by source |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table | .03710 | .03991 | .06868 | .08103 | .10475 | .07671 | .03710 |
| Simulated | .01748 | .02370 | .05696 | .05351 | .03428 | .03997 | .01747 |
| Recorded | .06604 | .07583 | .11346 | .10563 | .08050 | .11337 | .06610 |

[CL1437](../cl1437_matched_transfer/README.md) is the archived matched influence control. CL1354 starts with its auxiliary table training. Its replay uses the exact same commands and observations as CL1440. Local beat it on 8/12 table movements and 3/4 table histories, 16/16 simulated movements and 32/32 exposures to recorded movements. Local beat each of uniform weights, zero slopes and per-activation reset on all 60 movement exposures. Swapping both bounce blocks in each pass preserved all three aggregate retention gains. Local then gave .03710, .01748 and .06605. No second CL1354 replay in that order.

## When learning helped

| Return | First five, local / CL1354 | First five from nonzero request, local / CL1354 | First entire movement, local / CL1354 | Frozen after acquisition | Updates between movements only |
|---|---:|---:|---:|---:|---:|
| Table | .00581 / .00470 | .03942 / .12094 | .05148 / .05397 | .05375 | .04384 |
| Simulated | .02247 / .05638 | .02247 / .05638 | .01380 / .01998 | .01899 | .01772 |
| Recorded | .05482 / .08801 | .05482 / .08801 | .07304 / .08858 | .07228 | .06584 |

- The two right columns cover the full revisit. Continuing beat freezing after acquisition in every history, with 12 gains and zero losses on table, 10 and six simulated, 24 and eight recorded exposures. On Desk 51 alone, frozen won .07127 to .07304. Within-movement updates improved table, had a small average benefit on simulation despite nine losses, and lost on recordings in all histories.
- Isolating each source with assistance gave nearly identical error. At **first exposure** to simulated bounce, local gave .03956 vs .04166 isolated. At first exposure to Desk, local gave .14541 vs .12145 isolated and .10096 CL1354. The archive always normalizes its weights, even when none of the prior movements are close. The opening direction can effectively identify the source here. All simulated openings are positive and recorded openings negative. Test how to detect a lack of supporting experience on changed command directions before relying on such transfer.
- Removing opening similarity gave .03716, .01875 and .06880. Removing clock similarity gave .03728, .01793 and .06582. Cadence, command scales and physical setup covary.
- At the CL1430 one-count threshold, local found 44/73 table reversals vs 42 for CL1354 with five vs two false calls. Simulated 49/94 vs 47 with five vs four false. Recorded 48/104 vs 31 with 12 false each, including only 4/28 vs zero correct detections during unchanged requests. These are four exposures to 26 recorded reversals. Accuracy on these development tapes cannot establish damping, readiness or improved play.

## Reproduce

With the public Git object aa3cc1bef6b0 available locally, run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.affine_history_score
.venv/bin/python -m pytest -q tests/test_affine_history.py
```

The pinned replay used 60.82 CPU seconds. An earlier identical run before renaming the modules used 49.45 seconds. Five tests passed, including an independent weighted ridge solve, activation boundaries, clock alignment and pin verification.
