# CL058 · Earlier interception helped on a minority of higher shots

[Plan](PROTOCOL.md) · [Teacher](../../scripts/continual/early_drive.py) · [Score](../../scripts/continual/drive_score.py) · [Per-arrival results](results.json) · [Tests](../../tests/test_early_drive.py)

The practice teacher found a new legal early return for three of seven previous failures. **Two survived both 1 mm changes.** The required number was three. Stop this teacher on the stand. The only previously won higher shot was also recovered and made stable. The teacher's first geometric choice preserved this win but recovered zero new stable wins.

| Eight higher earned shots on the CL048 stand | Contact | Forward departure | Legal | Legal with both vertical shifts |
|---|---:|---:|---:|---:|
| Original direct player | 2 | 1 | 1 | 0 |
| First teacher choice with early contact | 4 | 3 | 2 | 1 |
| Any teacher choice with early contact | 6 | 6 | 4 | 3 |
| Any teacher choice at any time | 7 | 6 | 4 | 3 |

Each column counts distinct incoming shots. The teacher sees the simulated post-bounce ball path and chooses at most twelve different joint drives. Early requires actual contact at least one full control before the original nearest approach. Trials restart at the previous player's pre-stroke state with its velocities. We checked the original contact and return records from CL057 and reproduced all eight higher baselines. Eight lower wins were left alone.

The two new stable returns were launch 12654 leg 2 and 8621 leg 1. Launch 4921 leg 1 was legal twice with neither surviving both shifts. Launch 11192 leg 1 had 871 geometric intersections and zero speed and travel candidates, so remains in the denominator with zero attempts. This limited sample cannot establish physical impossibility. Different choices for different known flights give an optimistic estimate of coverage. They cannot be credited as an online player.

Cost was 16.33 CPU seconds including geometric sampling, 84 alternative motions, 16 original checks and 28 additional shifted trials. These were historical simulated prefixes only.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration changes timing metadata
# .venv/bin/python -m scripts.continual.early_drive
.venv/bin/python -m scripts.continual.drive_score
.venv/bin/python -m pytest -q tests/test_early_drive.py
```
