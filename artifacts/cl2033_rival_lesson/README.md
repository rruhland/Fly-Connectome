# Learning from the ball’s closest visible pass

**The camera measured a useful error even when the shot was lost.** Correcting it brought the predicted interception closer to the paddle center, yet saved one return and displaced one. Continuing to learn did not outperform the original geometric estimate.

The outgoing camera signal during the near pass was available on 42/98 trials and just five of 14 losses. A public inward pass was available on all 98. We combined it with the measured arm and optically fitted face to estimate the tangent component of the miss. At closest approach, the mean absolute differences against the evaluator were 5.1 mm lateral and 10.2 mm vertical. Seeing the earlier error and correctly predicting the next one are separate problems. The motor predicted errors of 10.9 and 16.3 mm after learning, vs 10.6 and 16.3 before.

| Proposed correction | Mean distance on face, mm | Nominal legal | All three heights legal |
|---|---:|---:|---:|
| Unchanged CL2017 | 36.24 | 84 | 77 |
| From earlier public experience | 30.69 | 84 | 80 |
| No added bias learning | 31.42 | 84 | 80 |
| Inverted context for writes | 30.18 | 84 | 79 |
| Latest experience only | 30.51 | 84 | 80 |
| Reversed joint correction | 41.46 | 80 | 72 |

[Development action check](PILOT.md). Each of 48 and 50 settled wide drives contributed the nominal motor, 22 signed coordinate probes and 40 balanced mixed changes in the native court. All 98 stock outcomes reproduced and six of fourteen lost shots had a winning variation. Each local inverse learned on the opposing development set. A cue reads the inverse once from the public arrival, estimates tangential offset from the end pose of the nominal movement, and biases the coupled joint reference, rates and timing. There is no search in the controller. The estimate for the next shot also incorporates the previous camera error from the original trajectory. The mapped motor changed 50 tapes. Earlier legal returns increased from 43 to 44, later fell from 41 to 40. The stable count includes the same tape replayed at ±1 mm.

The predictions and writes followed the original arm's history. Each intervention tested one stroke, with measured feedback and the CL2017 table correction. Changing the motion while leaving subsequent experience fixed does not estimate a whole-game effect. We did not advance to another roster or the 480 Hz clearance check. Future work should preserve outward speed and face direction while moving the point of impact.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_lesson.py) · [Tests](../../tests/test_rival_lesson.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lesson_practice earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lesson_practice next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lesson_trial earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lesson_trial next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lesson_score
.venv/bin/python -m pytest -q tests/test_rival_lesson.py
```
