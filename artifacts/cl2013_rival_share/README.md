# Does a second look help a wide stroke?

Yes on these isolated later drives. Whether carrying the learned gain helps is unresolved. The **ordinary** path already updates a scalar from earlier observed flight errors. A wide shot used to skip its revision after committing to movement. At the fourth additional read, update the six public flight features, reissue the wide joint decoder, then redistribute the earliest rate difference smoothly. The original four commands stay fixed. No action search or retrospective observations reach the learner.

The primary carried gain saved four earlier pressure strokes and cost two earlier settled strokes. [Development selection](TRANSFER.md) on 94 earlier opportunities chose the unit response to the weighted revision. This won 83 vs 80 and 78 vs 76 across all three perturbations. Timing alone won 80. Gains are the result of a joint replay with clearance checks. A native award can be lost on the further movement needed to finish an isolated shot.

| Archived movement | Opportunities | Original local | Carried | Unit | Held at .2 | Reverse | All heights, original → unit |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1987 settle | 41 | 39 | 37 | 38 | — | 32 | 38 → 35 |
| CL2000 earlier | 53 | 41 | 45 | 45 | — | 34 | 38 → 43 |
| CL1993 settle | 32 | 26 | 27 | 27 | 27 | 25 | 26 → 27 |
| CL2000 next | 52 | 40 | 42 | 42 | 42 | 35 | 36 → 40 |

The two later archives show no lost nominal awards with unit response. Their original historical receipts were 26 and 41. [Resume record](RESUME.md) explains the original late clearance stop on the last archive. Pressure's measured jerk per speed rose from 1,085 to 1,152 at similar speed (1.281 to 1.285). The carried gain reached 1,113. A held gain tied nominally. Test the effect on complete play with smoother movement. Starts overlap within a pair and changes alter future rallies. These are neither independent samples nor match scores. Saved runs took 179.9 CPU seconds, excluding a stopped prefix.

For the final panel run the resume entry point directly. It uses the already-published CL2007 stock witness to validate through the later stop.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_share.py) · [Tests](../../tests/test_rival_share.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_share_sample prior
taskset -c 0 .venv/bin/python -m scripts.continual.rival_share_sample earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_share_sample settle
taskset -c 0 .venv/bin/python -m scripts.continual.rival_share_resume
taskset -c 0 .venv/bin/python -m scripts.continual.rival_share_select
.venv/bin/python -m pytest -q tests/test_rival_share.py
```
