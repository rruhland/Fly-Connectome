# CL2059 · Revising a stroke in motion

The primary candidate got **86/98** nominal returns and displaced two existing successes. Reject it. Removing the short center adjustment, a planned comparison selected **after** the first results, improved 84 to **87**, with no prior wins lost. It also saved the third incoming shot on a separate archive. That warrants a complete-game test. It does not establish a higher median.

[Independent motion check](AUDIT.md) · [Separate local test](TRANSFER.md)

We paired settled wide returns from [CL2017](../cl2017_rival_guarded/README.md) and [CL2028](../cl2028_rival_fresh/README.md) with identical native starts. After four control ticks the [CL2053](../cl2053_rival_transit/README.md) estimator can revise the incoming forecast. The new drive preserves the joint displacement already made, uses the rate difference to smooth the transition and reduces the remaining offset to zero near the predicted encounter, subject to clipping. It starts bounded vertical support 4 mm earlier. Later camera observations update the estimator whether the shot succeeds or fails. A calibrated model with subsequent writes disabled and one learning from scratch help distinguish current feedback from prior knowledge.

| Selected version | Previous legal | Revised | All three heights, previous → revised | Revised frozen | Revised from scratch | Measured jerk / speed, previous → revised | Minimum sampled gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier 48 | 43 | 45 | 41 → 43 | 45 | 45 | 959 → 998 | 12.05 mm |
| Next 50 | 41 | 42 | 36 → 37 | 41 | 42 | 943 → 958 | 5.71 mm |
| Separate 26 | 19 | 20 | 16 → 17 | 20 | 20 | 993 → 1030 | 4.50 mm |

Across 124 opportunities, 107 versus 103 local wins. Continuing with previous experience beat the static estimate by one and tied the cold learner on total. This is weak evidence for the value of updating. The arm still moved with higher normalized jerk on average, within the 5% screen. All selected movements had positive sampled gaps during their evaluated prefixes. Two losing prefixes in each group ended early. The check does not cover the rest of each match, or physical hardware. Selection on the first two groups makes them development results.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_glide59.py) · [Tests](../../tests/test_rival_glide59.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_glide59_play earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_glide59_play next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_glide59_audit earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_glide59_audit next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_glide59_transfer
taskset -c 0 .venv/bin/python -m scripts.continual.rival_glide59_score
.venv/bin/python -m pytest -q tests/test_rival_glide59.py
```
