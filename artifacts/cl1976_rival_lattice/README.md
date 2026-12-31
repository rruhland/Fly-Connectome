# CL1976 · Learn the last part of the swing from useful and failed variations

The learned adjustment recovered **four more of 50** earlier wide movements without displacing a nominal success. These are isolated historical interventions. Only a new game can measure how the resulting ball changes the next opponent response.

| Legal returns | Earlier CL1966 | Expanded CL1973 | Learned adjustment |
|---|---:|---:|---:|
| CL914, 21 | 19 | 19 | 20 |
| CL1970, 29 | 18 | 20 | 23 |
| CL914 legal across three heights | 16 | 19 | 20 |
| CL1970 legal across three heights | 14 | 18 | 20 |

[Practice](PRACTICE.md) used 32 natural CL909 approaches, each with five additional lateral positions in simulation, 63 moves per approach. Preserve every prior forecast error while translating the incoming ball and estimated lateral coordinate together. Use the earlier prepared arm, deliberately keeping its movement fixed as position changes. This cannot predict what a real opponent or a different preparation would have done. The nominal control checked the earlier actual outcomes. In total 7,232 of 12,096 training movements were legal. At the smallest displacement only two of 32 original expanded drives scored and ten situations admitted a success among the alternatives. Contact alone is an inadequate reward.

The readout stores a direction in joint space using a weighted combination of landing margin, outgoing velocity, approach, legal credit and movement cost. It also tests an inverse of measured change in ball motion per joint change. A regularized local fit on earlier situations with the weighted direction won 132 of 192 simulated cases, compared with 127 using the expanded stroke. When fitting corrections each practice query excludes all memories from its own game. On the 32 natural practice cases both won 30. The prior CL1973 motor has seen CL909. The [chosen rule](TRANSFER.md) uses only optical forecast, reference, two encoder samples and the earlier direct motor output. No search or native evaluation in play.

Rapid measured turns/s changed from 4.54 to 4.3 on CL914 and 4.41 to 4.8 on CL1970. Absolute jerk changed from 1301 to 1320 and 1304 to 1291 rad/s³. Gains at fixed starts justify a game comparison. The first transfer invocation stopped before grading due to deserializing an integer choice as a float. It now checks exact integrality before conversion. No refitting followed.

[Protocol](PROTOCOL.md) · [Results](transfer.json.gz) · [Code](../../scripts/continual/rival_lattice.py) · [Tests](../../tests/test_rival_lattice.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lattice_train
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lattice_pilot
taskset -c 0 .venv/bin/python -m scripts.continual.rival_lattice_transfer
.venv/bin/python -m pytest -q tests/test_rival_lattice.py
```
