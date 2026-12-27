# CL1881 · Learning to move the face without a ball score

**Mean depth error fell from 2.48 to 1.24 mm on the subsequent exercises.** Generalization of that movement came with extra vertical and angular error. Two gains under every timing shift on recorded camera histories failed to transfer to [fresh responsive drops](../cl1882_depth_rescue/README.md).

Rehearse an equal number of 4 mm shifts each way at the first cyclic revision, including drops without drift alerts. Use 22 eligible starts of 48 original [CL1880](../cl1880_rim_authority/README.md) movements. At the projected deadline compare quantized joint angles to an unmodified rehearsal. A public Ready linearization estimates depth and height change. Preserve vertical position and speed, pitch, smoothness and settling in the objective. The [fit](../../scripts/continual/depth_practice_fit.py) uses 36 rounds of 18 paired perturbations, 18 learned rate weights and no backpropagation. The player only needs phase, signed intent, three existing public response estimates and relative joint commands and rates. Earlier lift behavior used bounce practice. No simulated contact outcome enters this new exercise.

| Later 39 eligible movements, both signs | Fixed direction | Learned |
|---|---:|---:|
| Signed displacement toward target, mm | 1.523 | 2.947 |
| Absolute depth error, mm | 2.482 | 1.237 |
| Unwanted vertical motion, mm | 1.583 | 1.764 |
| Unwanted pitch, degrees | .311 | .368 |
| Vertical change, mm per read | .457 | .474 |

In the [play comparison](../../scripts/continual/depth_practice_score.py) use the frozen [weights](fit.json.gz) only when the original CL1880 warning is present. Recompute each arm's responses from issued commands. Images and deadlines remain those of the reference. Keep all 72 subsequent drops, 10 changed tapes.

| Adjustment | Powers | Timing floors 45 / 50 mm | Reached 1 / 2 / 3 / 4 | Rapid measured turns | Jerk per speed | Tail ° |
|---|---:|---:|---|---:|---:|---:|
| None | 129 | 115 / 115 | 60 / 36 / 17 / 9 | 70 | 528.50 | .930 |
| Fixed direction | 131 | 115 / 115 | 60 / 37 / 18 / 9 | 72 | 528.78 | .928 |
| Learned | 131 | 117 / 117 | 60 / 38 / 17 / 9 | 73 | 529.06 | .922 |
| Learned reversed | 129 | 114 / 114 | 60 / 36 / 17 / 9 | 70 | 528.09 | .935 |

The gains vs unadjusted on 187215 and 187219 survive all thirteen shifts and omission of either history. No losses. Compared with fixed direction, one new pair and one lost third. The 48 practice records went from 74 to 76 powers. Holding the new term's body estimate at Ready changed only one practice movement and no subsequent command. The original online body updates remained active elsewhere. Evidence here supports offline motion practice, with no demonstrated benefit from updating this additional input. Measured speeds 20.12 vs 20.09 °/s. Extra rapid turns and jerk fail the smoothness requirement. Training 10.64 and evaluation 9.97 CPU seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/depth_practice.py) · [Tests](../../tests/test_depth_practice.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.depth_practice_fit
.venv/bin/python -m scripts.continual.depth_practice_score
.venv/bin/python -m pytest -q tests/test_depth_practice.py
```
