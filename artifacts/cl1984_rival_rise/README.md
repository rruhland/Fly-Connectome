# CL1984 · A later image rarely rescues an active drive

**Keep the earlier motor.** The acquired CL1976 readout helped on prior isolated returns. It preserved the same 24 of 32 legal shots as CL1973 on altered CL1979 trajectories. A second optical revision failed its [practice screen](PILOT.md). The [transfer](TRANSFER.md) test retained timing as a diagnostic.

Recover early preparation and the actual incoming cue including after re-serves. The stored 295 and 325 snapshots cover both CL1979 players. Intervene only on the original active low and wide turns, outside withdrawal and high preparation. Practice has 39 CL909, 30 CL914 and 36 CL1970 movements. Exclude the query game from the new CL909 residual fit. Test every original position and both 1 mm height shifts, keeping the issued controls. The reference replay matches the recorded prefix through the earlier of recovery or the tested interval, including joint readings. The first attempt incorrectly extended the prefix across a new recovery and stopped. The new assertion and scope are recorded in the [transfer note](TRANSFER.md).

| Movement | [Practice](pilot.json.gz) legal / all heights | [CL1979](transfer.json.gz) legal / all heights |
|---|---:|---:|
| CL1966 | 89 / 80 | 24 / 24 |
| Expanded CL1973 | 92 / 89 | 24 / 23 |
| Local CL1976 | 96 / 91 | 24 / 24 |
| Shift timing alone | 95 / 93 | 25 / 25 |

A new velocity estimate became available for all 137 movements after a median of 12 reads. Completely retiming changed 70/105 practiced tapes, saving none and displacing one nominal award. On transfer it changed 24 tapes and saved one with no displacement. All four alternatives contacted 31/32. Median nominal contact radius among contacts changed from 27.9 to 26.0 mm comparing local and retimed, but RMS second differences divided by RMS issued rate on the full normalized tapes rose from .162 to .184. The isolated alteration does not cover changes in subsequent perception, recovery or other incoming shots. No online-learning or game claim.

[Protocol](PROTOCOL.md) · [Results](transfer.json.gz) · [Code](../../scripts/continual/rival_rise.py) · [Tests](../../tests/test_rival_rise.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_rise_capture 0
taskset -c 0,4 .venv/bin/python -m scripts.continual.rival_rise_capture 1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_rise_native
taskset -c 0 .venv/bin/python -m scripts.continual.rival_rise_transfer
.venv/bin/python -m pytest -q tests/test_rival_rise.py
```
