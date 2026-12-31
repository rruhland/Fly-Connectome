# CL2025 · Can one starting posture preserve two returns?

**Keep the prior player.** On CL1987 the new posture rescued six misses and displaced two wins. On CL1993 it preserved all wins from the unnecessary warnings but lost a high return. Its sole gain was less stable and came later in that same historical game. A complete game could already have ended at the new loss.

| Matched warnings | Contacts | Legal | Legal at all three heights | Nominal gains / losses |
|---|---:|---:|---:|---:|
| CL1987 recorded | 4 | 4 | 4 | 0 / 0 |
| CL2006 fast | 7 | 6 | 6 | 6 / 4 |
| Common posture | 10 | 8 | 8 | 6 / 2 |
| Common posture plus direct travel | 10 | 8 | 8 | 6 / 2 |
| CL1993 recorded | 5 | 4 | 4 | 0 / 0 |
| CL2006 fast | 4 | 3 | 2 | 1 / 2 |
| Common posture | 6 | 4 | 2 | 1 / 1 |
| Common posture plus direct travel | 7 | 4 | 3 | 1 / 1 |

The same [CL2006 early warning](../cl2006_rival_reserve/README.md) selected 11 of 181 and eight of 139 follow-ups. The unchanged offers include 153 and 112 nominal wins. None of the first three offers changed in CL1987. One third offer on CL1993 gained contact without an award. Pooled gains after omitting the best launch were three, but both sets lost prior wins. Both displaced CL1987 returns were contacted. CL1993 game 7 lost offer index 5 and gained index 12. These are isolated returns conditional on the original history. The two changes cannot be added to a game score.

## Acquisition and motion

The [motor](../../scripts/continual/rival_crossing.py) estimates sustainable speeds from public encoder differences over eight reads of CL909. It infers starting angles from which each demonstration could reach the needed position before its terminal drive. There were 1,098 ordinary CL908 and 3,268 high CL2006 examples after filtering. The new posture balances the two sets of travel bounds, prioritizing ordinary reach in a conflict. Wrist pitch landed at .456 rad between the original 1.587 and the high −.221. The direct treatment also recalculates ordinary travel from this new reference using the CL2022 decoder when a warning is unnecessary. Both high branches use the CL2006 fast motor. No backpropagation, teacher or simulator state in the decision.

From recovery +8 until the earliest contact or comparison boundary, all five measured joints together made 5.87 to 1.87 and 5.91 to 1.60 rapid turns per second comparing recorded to direct. RMS speed moved from 1.476 to 1.463 and 1.414 to 1.316 rad/s. Measured jerk per speed fell from 1,024 to 755 and 950 to 773 s⁻². Normalized command RMS moved from .286 to .260 and .266 to .224. Issued jerk per speed fell from 2,273 to 1,423 and 2,149 to 1,436 s⁻². No local guard stops. The transfer arm also moved more slowly.

The [native pilot](../../scripts/continual/rival_crossing_trial.py) reissued the original measured trajectory and checked contact and legal credit on every triggered flight. Changed arms rejoin the archived incoming ball at the public cue. The 456 grades include plain command reissues at nominal and ±1 mm incoming heights, controls and additional late-only drives on high arrivals. Stability uses unchanged nominal commands. The comparison retains the assisted tracker, overhead view, historical optical estimates and original opposing returns. It cannot measure online improvement, opponent adaptations, clearance during recovery, game medians, physical readiness or fresh performance. Further work could use later public opponent movement to separate high and ordinary replies before committing the wrist.

## Reproduction

Keep the [protocol](PROTOCOL.md) and prior inputs in the CL1725 environment. Generate in a separate checkout with both new gzip archives and summary absent. CPU 2 is required by the historical native court. Saved stages used 60.21 CPU seconds including scoring and child processes, excluding inspection and tests. Timing and hashes of regenerated archives may vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.rival_crossing_trial development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_crossing_trial transfer
taskset -c 2 .venv/bin/python -m scripts.continual.rival_crossing_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rival_crossing.py
```

[Results](summary.json) · [Scoring](../../scripts/continual/rival_crossing_score.py) · [Tests](../../tests/test_rival_crossing.py) · [Checksums](files.sha256)
