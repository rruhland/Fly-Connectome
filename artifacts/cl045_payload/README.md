# CL045 · Racket mass and balance change which shots succeed

[Plan](PROTOCOL.md) · [Native replay](../../scripts/continual/payload.py) · [Score](../../scripts/continual/payload_score.py) · [All pairwise contrasts tested](results.json) · [Restoration test](../cl046_load_response/PROTOCOL.md)

On the stand, reducing total simulated racket mass from 115 to 85 g preserved 40 face hits on 61 rapid shots but dropped from 35 to 28 reliable returns. Adding weight on the clamp cost five reliable rapid returns. The same mass change had different effects across fixtures and arrival heights. Treat these as sensitivity results for the simulated arm. We have no measurement of the user's racket, fastening or gripper compliance.

All 203 archived starts per load and fixture used exactly the same public observations, joint positions, references and TT2051 commands. Recompile the blade and handle geometry masses before MuJoCo builds the body's center of mass and inertia. The blade center stays 92 mm from the paddle origin. For the first three configurations below, the handle contributes 15/115 of total mass and the center of mass lies 81.37 mm along the paddle axis from the origin. The fourth has a 100 g blade and 60 g handle. Its center of mass is 61.44 mm from the origin. The 115 g original replay matched every CL028 nominal and stress award on both fixtures.

## Outcomes

A paired award requires a legal return on the original trajectory and on both ±1 mm perturbations at commitment with unchanged commands. Face uses the projected contact on the 76 mm radius blade as in CL026. Changes count gained and displaced paired awards against the original on the same fixture. The 61 rapid approaches include 34 low ones. TT2052 includes 59 low shots in 142. These are two archived samples with repeated launches. They bypass earlier recovery, camera acquisition and opponent reactions.

| Load | Rapid face hits | Rapid legal / paired | Gained / lost | TT2052 face hits | TT2052 legal / paired | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| Clamp 115 g | 18 | 16 / 10 | — | 99 | 84 / 69 | — |
| Clamp 85 g | 18 | 18 / 9 | 1 / 2 | 99 | 88 / 74 | 11 / 6 |
| Clamp 160 g | 20 | 12 / 5 | 1 / 6 | 96 | 61 / 45 | 2 / 26 |
| Clamp 160 g weighted handle | 20 | 16 / 9 | 1 / 2 | 99 | 73 / 49 | 1 / 21 |
| Stand 115 g | 40 | 38 / 35 | — | 110 | 84 / 67 | — |
| Stand 85 g | 40 | 35 / 28 | 1 / 8 | 111 | 73 / 43 | 0 / 24 |
| Stand 160 g | 40 | 38 / 34 | 1 / 2 | 93 | 79 / 57 | 13 / 23 |
| Stand 160 g weighted handle | 40 | 38 / 34 | 1 / 2 | 98 | 78 / 62 | 11 / 16 |

Redistributing the same 160 g toward the handle on the clamp gained five paired rapid wins and lost one, all with the same total count of face hits. On the stand it changed no paired rapid award. Moving weight changes inertia as well as center of mass.

## Motion and next test

Compare each intervention at the same pre-impact tick as CL040. Use the TT1065 optical arm map on the resulting encoder readings. On higher rapid arrivals, 160 g on the clamp lowered the blade by a median 23.3 mm while 85 g on the stand raised it 12.5 mm. On low rapid arrivals the corresponding medians were −5.3 and +4.0 mm. The native simulation changes the response at impact as well as the earlier arm movement. The test does not identify either as the sole cause. Missing readings, contact masks, matched medians, exact changes by arrival, height and body are in the results.

The heavy clamp and light stand met both criteria for an action test. For those two fixtures respectively, all 32 paired awards lost across the two samples still made nominal contact. Their median angle changed by +1.25° and −1.55° in an exploratory comparison. CL046 tests whether correcting the angular or timing changes restores performance. No online adaptation credit here. The four runs cost 167.79 CPU seconds including setup for 3,286 trials.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native regeneration
# for r in original light heavy handle; do .venv/bin/python -m scripts.continual.payload "$r"; done
.venv/bin/python -m scripts.continual.payload_score
.venv/bin/python -m pytest -q tests/test_payload.py
```
