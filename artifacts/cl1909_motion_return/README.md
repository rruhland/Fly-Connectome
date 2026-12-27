# CL1909 · More pairs cost first lifts when the ball softened

**The rehearsed player tied the original at 16 powered lifts.** It reached three pairs instead of one. Two openings were lost at lower restitution. No triples. Keep the original.

[Correct four-history summary](summary.json) · [Independent simulation](../../scripts/continual/motion_return_score.py) · [Controller](../../scripts/continual/motion_return.cjs). The generic statistics in `results.json.gz` grouped offers in fours. Use [the history report](../../scripts/continual/motion_return_report.py) for all group and omission figures. Every other statistic is unchanged.

## What ran

Three separate responsive trajectories for each of 24 new simulated drops. Both new players used the [CL1908](../cl1908_motor_rehearsal/README.md) direct rate readout. The original was the reference from [CL1902](../cl1902_repeat_damping/README.md). Six no-release controls waited. Each player received the same initial preparation and table-derived encoder model. The bend, delay, oscillations, camera, ball drift and release varied in the existing simulation family. Constant restitution .62 and .54 exchanged at offers three and five in each history without an announcement. Two histories began at each level. Started 23 times out of 24 on each player. The views diverged on all 23 active offers. The independent reissue checked every command, measured pitch and contact.

Count uninterrupted powered rises after the initial contact at blade velocity above 50 mm/s, before expiry. Floor sums minima over 13 shifts from −10 to +10 ms. The frozen comparison reuses the selected player's images but freezes encoder learning after preparation. No cross-release memory yet. These are development tests.

| Results in 24 offers | Original | Recent only | Rehearsal |
|---|---:|---:|---:|
| Powered at 45 / 50 mm | 16 / 13 | 15 / 10 | 16 / 11 |
| Floor at 45 / 50 mm | 15 / 11 | 14 / 8 | 13 / 10 |
| Open / reach two / three | 15 / 1 / 0 | 11 / 4 / 0 | 13 / 3 / 0 |
| Powers on .62 / .54 | 13 / 3 | 15 / 0 | 15 / 1 |
| First per setup | 1 0 1 0 | 2 0 1 0 | 2 0 1 0 |
| First two / switch / restore | 4 / 8 / 4 | 6 / 5 / 4 | 5 / 6 / 5 |
| Minimum net gain dropping one setup | 0 | −2 | −1 |
| Frozen at 45 mm | 16 | 16 | 15 |

The rehearsed controller only changed the nominal score over its frozen version at 190903, crossing the threshold on its opening. More than half the weak offers missed even with the original. New controllers put more of the available movement into the second lift. At 190904 the first powered opportunity fell from 49 mm to 42 mm. The firmer ball at 190905 gave 84 / 36 mm with original and 71 / 47 mm with rehearsal.

| Five-axis movement on common time windows | Original | Recent only | Rehearsal |
|---|---:|---:|---:|
| Measured / issued rapid turns | 7 / 13 | 10 / 7 | 11 / 8 |
| Measured speed °/s | 19.72 | 19.02 | 19.72 |
| Measured jerk per speed s⁻² | 463 | 489 | 454 |
| Full 500 ms travel after own expiry ° | .12 | .37 | .42 |
| Active time to own expiry over all offers s | 18.50 | 18.30 | 18.27 |

The later speed advantage in CL1908 did not survive on new setups. Rehearsal reduced the normalized jerk at comparable speeds, but prolonged settling and increased measured rapid turns. No single gain met the strict timing, turns, speed and jerk screen. No hardware changes or claims. Rendering 365.13 CPU s, verification 179.59.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/motion_return.py) · [Tests](../../tests/test_motion_return.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.motion_return 0
.venv/bin/python -m scripts.continual.motion_return 1
.venv/bin/python -m scripts.continual.motion_return_score
.venv/bin/python -m scripts.continual.motion_return_report
.venv/bin/python -m pytest -q tests/test_motion_return.py
```
