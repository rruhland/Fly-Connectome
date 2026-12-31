# CL1971 · A short causal average reduces the motion cost of turning

The learned branch begins turning before the opponent replies. Averaging four successive target references during that early interval retained the legal returns of the hard turn. The arm then spends its ordinary rate budget on the next change. A second method that continued braking into the next movement lost one practice win. See the [initial correction](BOUNDARY.md) and [transfer choice](TRANSFER.md).

| CL914 active approaches | Original | Hard turn | Average |
|---|---:|---:|---:|
| Legal, of 47 | 33 | 42 | 42 |
| Legal across three heights | 32 | 38 | 39 |
| Rapid measured turns/s | 4.53 | 8.32 | 7.38 |
| Measured jerk in rad/s³ | 1170 | 1585 | 1533 |
| Jerk per speed in s⁻² | 937 | 1003 | 965 |

The extra movement remains costly compared with ordinary play. Advance only as a reduction of an existing preparation cost. These are matched development legs, excluding unaffected calls from the movement comparison. The controller did not receive shifted heights or earlier scores.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rival_damping.py) · [Tests](../../tests/test_rival_damping.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_damping_native
taskset -c 0 .venv/bin/python -m scripts.continual.rival_damping_transfer
taskset -c 0 .venv/bin/python -m scripts.continual.rival_damping_score
.venv/bin/python -m pytest -q tests/test_rival_damping.py
```
