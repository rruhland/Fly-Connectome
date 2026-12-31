# CL2106 · A descent first seen from the wrist

**Recovered the opportunity to play. Do not use this for clearance.** The gripper camera still saw almost every higher drop in [CL2104](../cl2104_release_energy/README.md). The fixed camera saw none at rest at the two highest settings. From [2,032 earlier public mark pairs](prior.json) learn to predict the fixed view's height from the rotated wrist projection. While the arm is stationary, improve that estimate when observations from both views arrive. Keep the existing movement and limits. Preserve the two-view check at entry. No knowledge of true release, camera geometry changes, actual blade, contact or time of impact reaches the learner.

Eight releases across eight simulated mechanical and optical conditions per row. Every cell shows powered openings / consecutive pairs. No triples. Each legal return requires upward face speed above 50 mm/s and flight and separation of at least 45 mm. The first physical contact is uncredited.

| Added fall | Starts / 64 | Previous | Updating | Visual map fixed | Both frozen | Updating at 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| None | 56 | 39 / 1 | 42 / 3 | 42 / 3 | 39 / 1 | 37 / 2 |
| 80 mm | 63 | 40 / 4 | 50 / 6 | 50 / 6 | 52 / 2 | 50 / 5 |
| 160 mm | 59 | 0 / 0 | 28 / 9 | 28 / 8 | 29 / 4 | 28 / 8 |
| 240 mm | 63 | 0 / 0 | 29 / 7 | 28 / 7 | 32 / 1 | 29 / 7 |

At +160 mm, on 140 later public pairs before assimilation, mean absolute height disagreement fell from 22.9 to 12.4 mm. Seven new powered pairs vs both frozen, two displaced and one fewer opening. Resetting the visual map per offer still gave nine pairs. The difference mainly depends on the other updating components. Reversing visual updates gave six pairs. Normalized measured jerk at this height rose from 404 frozen to 437. Five pairs under constant restitution. Of 59 activations, 31 recorded a single physical contact. Neither previously blind condition reached the required 33 openings. No expanded rendering of this policy. All 76,800 commands reissued, 184.75 CPU seconds.

[The separate hand test](HAND.md) ran 48 simulated 640 × 480 MJPG scenes, stopping at a proposal before active movement. At +160 mm this cue activated on eight real descents within the simulation and six supported descents. Previously neither activated. At ordinary height both versions activated on seven of eight free and seven of eight supported. Zero activations on 16 still holds. The hand in this negative control continues to carry the ball. These cues do not establish that fingers have cleared the work area. No hardware, change to the launcher or physical drop recommendation.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/wrist_entry106.py) · [Tests](../../tests/test_wrist_entry106.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.wrist_entry106_fit
taskset -c 0 .venv/bin/python -m scripts.continual.wrist_entry106_panel 160 0 80 240
taskset -c 0 .venv/bin/python -m scripts.continual.wrist_entry106_hand
taskset -c 0 .venv/bin/python -m scripts.continual.wrist_entry106_score
.venv/bin/python -m pytest -q tests/test_wrist_entry106.py
```
