# CL2089 · How much time is left to steer the first rebound?

**A 47 ms median window left very little sideways control.** Giving the same change to the elbow and wrist after the activation cue achieved 10% of the earlier posture effect under signed dynamics and under 1% on the other three responses. At that late stage even the strongest three-axis command tested changed median lateral departure by just .006 m/s on the velocity-retaining model.

| Response | Prepared | After cue | Three axes after cue | Pairs at neutral | Best per room prepared | Best per room after cue |
|---|---:|---:|---:|---:|---:|---:|
| Signed | .2379 | .0239 | .0430 | 7 | 13 | 7 |
| Velocity retained | .2211 | .0007 | .0062 | 11 | 17 | 11 |
| Longer acknowledgement | .2205 | .0000 | .0029 | 7 | 11 | 7 |
| Moving lens with grip | .2203 | .0003 | .0051 | 1 | 3 | 1 |

The first three columns are median absolute differences in outgoing lateral velocity (m/s) for opposite movements on the **same** 54 eligible offers. Time from allowed movement to first contact ranged from 12 to 102 ms. Counts include ten waits in each 64-offer panel. The prepared and active tests translate the neutral [CL2087](../cl2087_joint_clock/README.md) movement by −16 to +16 counts with the same absolute braking limits, activation and expiry. The separate three-axis stress requests a saturated motion until expiry and contributes only first-contact sensitivity here. No reactive cameras or new decisions. A pair means consecutive powered returns of at least 45 mm rise and separation from the second physical impact.

The room-specific numbers use the best common offset for each of eight sets of eight offers, selected using the actual grades. A controller would have to learn its choice from earlier observations. These are opportunities in the tested family. Neither a general bound on response nor evidence for a ready posture on physical equipment. Test a learned correction starting from neutral and keep active motion for later vertical control.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/active_posture89.py) · [Tests](../../tests/test_active_posture89.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.active_posture89 signed coupled delayed shared
taskset -c 0 .venv/bin/python -m scripts.continual.active_posture89_score
.venv/bin/python -m pytest -q tests/test_active_posture89.py
```
