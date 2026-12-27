# CL1872 · A new set of changing arms did not reproduce the gain

**41 powered lifts for the combined motor vs 43 landing.** Both medians were two, with 20 of 24 acquiring a powered opening. Both five-lift runs stayed at five over all thirteen shifts. They occurred in the same four-drop history. Keep the ordinary landing response.

After seeing a 39 → 52 result on 24 changing drops in [CL1869](../cl1869_cycle_entry/README.md), repeat the comparison on new setups from the same simulator family. Six histories of A,A,B,A vary grip, mount, release, camera delay, damped response, ball and spin. Two histories change material only, two change body only and two change both at B. Use the inherited camera renderer. Each motor begins each drop from table-trained arm response, earlier bounce practice and automatic preparation. Neither receives the history labels or memories from earlier drops.

Generate 24 landing trajectories plus a new responsive combined trajectory on every one of 14 entries. On the other ten reissue the second controller against the full unchanged history. The [checks](../../scripts/continual/entry_repeat_score.py) verify the common public prefix, preparation, commands, measured response, contacts and timing stress. All eight hold trials stayed inactive. The actor reached the first different command at entry twelve times, four and five reads later once each.

| Controller | Powers | Minima 45 / 50 | Reached 1 / 2 / 3 / 4 / 5 / 6 / 8 | Rises | By slot |
|---|---:|---:|---|---:|---|
| Landing | 43 | 43 / 43 | 20 / 15 / 7 / 1 / 0 / 0 / 0 | 46 | 13 8 8 14 |
| Combined | 41 | 39 / 39 | 20 / 13 / 4 / 2 / 2 / 0 / 0 | 52 | 14 7 6 14 |

The combined response gained four powers on two drops and lost six on five, with history differences 0, +2, −2, −1, −1, 0. Both 187205 and 187208 rose from three to five. The second hit was slower on both, but the fourth arrived while the blade was moving upward at 139 and 120 mm/s, against downward travel on the ordinary motor. The count fell from four to two on 187212, with no later contact recorded on the combined branch. These measurements do not identify what would have happened beyond the simulation window.

| Controller | Rapid measured / issued | Measured speed °/s | Jerk per speed | Complete tail ° |
|---|---|---:|---:|---:|
| Landing | 31 / 20 | 20.49 | 472 | 1.332 |
| Combined | 30 / 24 | 21.02 | 511 | 1.422 |

Matched motion uses the common active duration on each pair. The tail covers 15 pairs with a recorded 500 ms after each branch's own stop. Four drops scored zero. One never activated. On 187204 there was no recorded contact after the initial collision. On 187218 and 187221 the next contact lacked upward blade speed. [CL1875](../cl1875_flight_support/README.md) reviews two cases of uninterrupted flight after a soft hit. [CL1874](../cl1874_return_phase/README.md) studies the warning of an approaching edge. [CL1873](../cl1873_credit_randomization/README.md) compares the learning rules. Generation 246.52 CPU s plus verification 82.35. Same family replication, no hardware qualification.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/entry_repeat.py) · [Tests](../../tests/test_entry_repeat.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.entry_repeat 0
.venv/bin/python -m scripts.continual.entry_repeat 1
.venv/bin/python -m scripts.continual.entry_repeat_score
.venv/bin/python -m pytest -q tests/test_entry_repeat.py
```
