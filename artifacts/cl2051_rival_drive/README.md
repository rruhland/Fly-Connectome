# Can more varied joint rates rescue wide misses?

**Stop this movement search.** In 1,148 alternative swings on the 14 lost CL2017 wide shots, just two of the eight positions not rescued in [CL2033](../cl2033_rival_lesson/README.md) yielded an award. Each was solved by one of 82 variations. Five of the other six cases still had a successful alternative. One previously reachable ball was lost. That misses the three-new-case requirement.

Earlier games 17 and 18 and next game 20 stood out. Their nominal encounters preceded the intended phase by 5.39, 8.12 and 6.71 control reads. Even the largest forward outgoing speed found on those shots was only 1.23, .84 and 1.52 m/s respectively. Training more of these rate corrections before resolving timing would leave the major errors intact. Check whether later incoming camera packets identify the changed speed soon enough.

Nominal native reruns include the archived guard control, [CL2047](../cl2047_rival_clear/README.md) alone and the same paired smooth rate directions about CL2047 on each shot. All archived movements were checked through the shared prefix. A search hit is an opportunity for offline teaching. This failure-only diagnostic did not test the winning actions or authorize any deployment change. No hardware, new starts, online-learning or whole-rally claim. Scored CPU cost 78.47 seconds.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_drive51.py) · [Tests](../../tests/test_rival_drive51.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_drive51_pilot earlier 0
taskset -c 0 .venv/bin/python -m scripts.continual.rival_drive51_pilot next 0
taskset -c 0 .venv/bin/python -m scripts.continual.rival_drive51_score
.venv/bin/python -m pytest -q tests/test_rival_drive51.py
```
