# CL1973 · Familiar strokes rarely saw the difficult inside shots

Only two of 32 earlier wide preparations ended up inside 20 cm of the centerline. We recovered the 270 native states at earlier preparation and ordinary cue for all 123 replies and 24 initial approaches from CL1970. The 29 wide uses supply the new comparison. See [practice](PRACTICE.md) and [transfer decision](TRANSFER.md).

Train 8,256 simulated optical-action examples with a wider spread in lateral position. Estimate the additional effect of body tracking errors from the CL909 practice motions. Of 36 combinations only the expanded library with the −.05 roll parameter and **no** error correction gained a nominal award on CL909. Retain only that one for comparison.

| Active wide drives | CL909 practice | CL914 | CL1970 changed games |
|---|---:|---:|---:|
| Prior legal | 29/32 | 19/21 | 18/29 |
| Expanded legal | 30/32 | 19/21 | 20/29 |
| Prior at all three heights | 27 | 16 | 14 |
| Expanded at all three heights | 29 | 19 | 18 |

The CL914 tie displaced one win. CL1970 gained two and lost none. Measured rapid turns/s on matched intervals rose from 3.65 to 4.54 and 4.27 to 4.41 respectively. Absolute jerk increased from 1271 to 1301 and 1265 to 1304 rad/s³. Keep this as a candidate with a motion penalty. Correcting the measured average angle error alone did not yield a better legal stroke. All these comparisons are diagnostic. None establish a match result or adaptation to a new body.

[Protocol](PROTOCOL.md) · [Results](transfer.json.gz) · [Code](../../scripts/continual/rival_endpoint.py) · [Tests](../../tests/test_rival_endpoint.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_endpoint_capture
taskset -c 0 .venv/bin/python -m scripts.continual.rival_endpoint_train
taskset -c 0 .venv/bin/python -m scripts.continual.rival_endpoint_native
taskset -c 0 .venv/bin/python -m scripts.continual.rival_endpoint_transfer
.venv/bin/python -m pytest -q tests/test_rival_endpoint.py
```
