# CL028 · Earlier stroke practice transfers to the stand, with a height tradeoff

[Protocol](PROTOCOL.md) · [Matched simulation](../../scripts/continual/body_transfer.py) · [Analysis](../../scripts/continual/body_score.py) · [All outcomes and displacement](results.json) · [Onset IDs and checks](cases.json)

**Keep the original qualifying fixture.** Moving the arm down 60 mm and back 130 mm greatly helped on low arrivals. It lost enough on higher ones to erase the nominal benefit on a second archive. The TT2051 motor mapping trained on the clamp still beat all three control mappings on the stand across both full panels. There is a useful component of prior learning here, but changing the mount alone cannot address the full game.

## One direct action on each approach

Each cell gives legal returns, then how many of those also succeeded with both +1 and −1 mm ball height changes at commitment. Identical TT2051 commands for each pair. Gains and losses count the change from clamp to stand at nominal height. The 34 low rapid arrivals include all of CL026.

| Source | N | Clamp | Stand | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| All rapid | 61 | 16 / 10 | 38 / 35 | 30 | 8 |
| Rapid low | 34 | 7 / 3 | 30 / 27 | 25 | 2 |
| Rapid higher | 27 | 9 / 7 | 8 / 8 | 5 | 6 |
| All TT2052 | 142 | 84 / 69 | 84 / 67 | 31 | 31 |
| TT2052 low | 59 | 25 / 19 | 38 / 32 | 23 | 10 |
| TT2052 higher | 83 | 59 / 50 | 46 / 35 | 8 | 21 |

Low means a projected ball center at or below 1.04 m at y = −1.53 m using public observations. Exploratory speed split at 4 m/s toward the arm gave 27/30 fast rapid returns on the stand versus 7 on the clamp, but 29 of those 30 were low. On TT2052, the higher group lost ground both at speed (14/28 vs 19) and below the cutoff (32/55 vs 40). The low group improved at both speeds. See the breakdown in the results file.

## Separating the learned contribution

Use the same TT2034 camera-to-posture prediction throughout. Change only how the movement generator is adjusted, following TT2052. The initial stroke, the mean practiced adjustment and a model fit with randomly permuted practice targets all have access to the same underlying posture predictor.

| Applied on stand | Starting stroke | Practice mean | Shuffled targets | Learned |
|---|---:|---:|---:|---:|
| Rapid 61 | 30 / 27 | 33 / 28 | 34 / 29 | 38 / 35 |
| TT2052 142 | 63 / 41 | 67 / 46 | 63 / 41 | 84 / 67 |

The predeclared test of prior practice passed, the test for broad fixture advancement failed. No weights changed after switching bodies. The rapid panel contains 33 launch IDs and TT2052 has 59. There are no shared launch or prefix IDs across panels. Multiple approaches from one launch are correlated and the archives have been used in development. This evidence concerns isolated simulated motor transfer. It does not establish live retention, online improvement, camera re-acquisition or streak statistics.

## Checks and reproduction

No initial clearance failures on either fixture across all 203 cases. Reproduced TT2052's four controls on all 142 clamp approaches, the original TT2051 rapid labels from CL023 and the 34 low nominal and paired comparisons from CL024 and CL026. Native practice took 78.02 CPU seconds for 3,092 trials at 480 Hz. See [CL026](../cl026_stand/README.md) for setup, clearance limits and how archival observations were held fixed.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.body_transfer
.venv/bin/python -m scripts.continual.body_score
.venv/bin/python -m pytest -q tests/test_body_transfer.py
```
