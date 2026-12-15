# CL299 · Twelve seconds with a white ball and one wrist camera

[Preregistered comparison](PROTOCOL.md) · [Runner](../../scripts/continual/long_drop.py) · [Scoring](../../scripts/continual/long_drop_score.py) · [Results](results.json) · [Original two-second study](../cl267_color_drop/README.md)

**All eight simulated releases lasted twelve seconds with the eleven-shot correction.** With a single table shot, three did. Removing or reversing the correction lost all eight. The extra table experience gained two runs in group A and three in B with no losses.

The correction transferred. There is no demonstrated survival advantage for within-drop updates or the learned timing on these assignments. Even frozen estimates and the separate zero-lead control reached 30 on all eight. Online updates produced seven more flights across the fixed observation period than frozen estimates. Flight count here can reflect a faster rhythm. Stop the scalar timing comparison.

| Simulated first release | 30 in A / B | Active at 12 s | Gained / lost by online | Total flights | Initial height MAE, mm | Median drift, mm |
|---|---:|---:|---:|---:|---:|---:|
| Frozen estimates, 50 ms | 4 / 4 | 8/8 | +0 / −0 | 286 | 14.9 (8/8) | 21.2 |
| Online, 50 ms | 4 / 4 | 8/8 | +0 / −0 | 293 | 14.9 (8/8) | 21.2 |
| Online, table motor lead | 4 / 4 | 8/8 | +0 / −0 | 293 | 14.7 (8/8) | 20.4 |
| Online, no lead | 4 / 4 | 8/8 | +0 / −0 | 292 | 22.3 (8/8) | 19.2 |
| One shot, online | 2 / 1 | 3/8 | +5 / −0 | 116 | 13.0 (8/8) | 50.3 |
| No correction, online | 0 / 0 | 0/8 | +8 / −0 | 13 | 12.8 (8/8) | 65.6 |
| Reversed correction, online | 0 / 0 | 0/8 | +8 / −0 | 8 | 18.7 (8/8) | 132.4 |

Each group has four grips and practice histories. A gain means the online 50 ms controller reached 30 uninterrupted verified flights from first contact when the listed control did not. A loss is the reverse. Height error is against 120 mm on awarded first contacts only. A missed first award receives the CL267 drift penalty of 200 mm. Total flights include later awards after any interruption.

## Uninterrupted flights from first contact

| Release | Frozen | Online | Table lead | No lead | One shot | Absent | Reversed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35+ | 36+ | 36+ | 36+ | 36+ | 2 | 1 |
| 3 | 35+ | 36+ | 36+ | 36+ | 1 | 1 | 1 |
| 4 | 37+ | 38+ | 37+ | 37+ | 1 | 1 | 1 |
| 7 | 36+ | 37+ | 37+ | 37+ | 37+ | 3 | 1 |
| 9 | 35+ | 36+ | 36+ | 36+ | 2 | 2 | 1 |
| 10 | 35+ | 36+ | 36+ | 36+ | 1 | 1 | 1 |
| 13 | 37+ | 37+ | 37+ | 37+ | 1 | 1 | 1 |
| 14 | 36+ | 37+ | 38+ | 37+ | 37+ | 2 | 1 |

Plus signs indicate the arm was still bouncing the ball at the cutoff. The detailed results include command counts and termination reasons.

## What transferred

All seven controllers use an explicit task switch, a supplied bouncing motion, optical arm geometry learned at the table and a ball detector. The first four use the same wrist correction inferred from the first frame after eleven table shots, with prior passive calibration and motor experience. The last three change that correction only and retain the 50 ms lead. The table lead of 61.24 ms comes from the earlier TT653 joint response model. The adaptive variants update tilt, rebound and gravity during the release. None inherits a prior bounce episode. Even the absent control retains the optical geometry.

These are development replays of the same eight CL267 assignments. The camera is simulated, gripper mounted, 124° vertical field of view, 384 × 288 RGB at 60 Hz. Two physics settings jointly change gravity, ball and paddle mass, actuator gain, drag, friction, damping and command delay. There is no hardware evidence. The stored table distributions and table commands stayed unchanged during the switch. A return to active table play remains untested in this comparison.

## Audit and reproduction

All eight frozen controls matched the first 120 public records and actions and the original event prefix. The runner reissued every command using public history and replayed each native physics tape in a second world with collision checks. The 56 recordings contain 26,150 commands. They used 1117.66 worker CPU seconds including reissue and native replay, excluding separate scoring.

Use the CL161 environment with one numerical thread per worker. Run `python -m scripts.continual.long_drop 0 3 4 7 9 10 13 14` in a scratch checkout to regenerate the recordings. Separate processes may take disjoint subsets of the indices. Run `python -m scripts.continual.long_drop_score` to audit the archive. The runner writes new timing and hash records when rerun.
