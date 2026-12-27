# CL1848 · The arm followed the intended response more closely and lost lifts

**An earlier movement can alter the arm before contact one on 44 of 72 simulated offers.** We improved the match between expected and actual early movement on both panels. We also lost two openings and six powered lifts net. Keep the controller unchanged.

## From prior experience to movement

Keep [CL1840](../cl1840_kernel_recall/README.md)'s observation order, preparation similarity, learned eight-tap responses, direct rates and live within-stroke feedback. Treat the current slow preparation's estimate as what the policy expects, and memory of earlier fast motion as a better description of the arm. A four-tap causal filter transforms the feasible rate proposal into a new request. It aims to produce the expected mechanical response without modifying the high-level actor's estimate. The filter is determined before the movement. No later measurements enter that choice. Keep the fixed visual history, original activation, pan, roll and deadline. These films use previously practiced bounce movements.

For each pitch axis, minimize squared response mismatch after convolving the remembered impulse with the rate filter. Parameterize the filter as identity plus three first differences of consecutive proposed increments. Add .15 times the squared magnitude of the three coefficients to the loss, solve linearly, then clip coefficients to ±.5. The filter has unit sum on a complete unconstrained response. Rounding, early stopping and the original limits can change travel. The temporary [C++ adaptation](../../scripts/continual/response_shape_play_score.py) uses only dormant coefficients in the existing loop, with original sources retained. Each role stores only the effects of its own commands. The exchange uses the next complete ordinary donor for the required earlier slots, transferring all weights. First-use compares the common starting estimate to the current Ready estimate, without earlier stroke measurements.

## Play

Reissued every ordinary movement exactly and checked measured pitch, nominal contacts, both counts and both timing minima. Same [CL1840 scoring](../cl1840_kernel_recall/README.md), with consecutive powered lifts from contact two, blade upward speed above 50 mm/s, 13 timing offsets spanning ±10 ms. Cells pair 48 original and 24 varied offers, including three inactive.

| Correction | 45 mm lifts | 50 mm lifts | Floors 45 mm | Floors 50 mm | Measured rapid turns | Issued rapid turns |
|---|---:|---:|---:|---:|---:|---:|
| None | 77 / 34 | 74 / 33 | 71 / 32 | 68 / 32 | 42 / 2 | 36 / 3 |
| Match | 72 / 33 | 70 / 33 | 68 / 32 | 63 / 32 | 42 / 8 | 32 / 6 |
| Reverse | 71 / 30 | 67 / 29 | 62 / 29 | 60 / 28 | 54 / 9 | 43 / 7 |
| Exchange | 69 / 31 | 67 / 31 | 64 / 29 | 63 / 29 | 52 / 6 | 40 / 5 |
| First-use | 75 / 33 | 72 / 32 | 71 / 31 | 69 / 31 | 42 / 4 | 45 / 7 |

Match changed 34 / 14 movements, 30 / 14 before the original first contact and all 48 before the original second. Lost one power on each of 181308, 181312, 181320, 181324, 181348 and 182007. Lost two on 182022. All gains came from two on 182008, a known sensitive case in [CL1843](../cl1843_response_split/README.md).

## What did the better prediction buy?

On the 34 / 14 changed offers, pass the ordinary issued rate sequence through the Ready model. Compare observed pitch increments from each candidate with that same reference. This is a tracking test against an assumed intention. It differs from CL1840's forecast assuming the current command holds.

| Pitch MAE in counts | Ordinary | Match | Reverse | Exchange |
|---|---:|---:|---:|---:|
| First five | .989 / .806 | .735 / .678 | 1.164 / .927 | 1.098 / .950 |
| Two-read sums, first five | 2.038 / 1.623 | 1.419 / 1.318 | 2.433 / 1.870 | 2.265 / 1.942 |
| Full active motion | 1.180 / .819 | .967 / .836 | 1.502 / .992 | 1.476 / 1.051 |

On all active offers, duration-weighted whole-arm measured speed changed from 19.47 / 19.43 to 18.44 / 18.81°/s. Measured jerk per speed fell from 478 / 483 to 469 / 478 s⁻². Issued jerk per speed went from 532 / 563 to 536 / 563. Worst measured pitch travel over up to 16 samples after the cut went from 2.506 / 2.691 to 1.945 / 2.693°. The original panel slowed more than 5%, the varied panel had more rapid turns and neither met the play criterion. Further matching to an inferred motor intention would need an independent reason to expect a better rebound.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/response_shape_play.py) · [Tests](../../tests/test_response_shape_play.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.response_shape_play_score
.venv/bin/python -m pytest -q tests/test_response_shape_play.py
```
