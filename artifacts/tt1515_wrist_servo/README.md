# Wrist compensation during fast blocks

A wrist correction driven by the encoders earned **26/72** on the historical [TT1473 cuts](../tt1473_unified_wings/README.md). At the same fitted settings, disabling it dropped the score to 19. The correction recovered eight shots and displaced one win relative to that control. Against the incumbent it gained 16 and lost 14. Keep the incumbent. The [protocol](protocol.json) required at least four net gains and at most four displaced wins.

| Control | Contacts | Legal | Left / 42 | Right / 30 | Gained vs prior | Lost vs prior |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent | 68 | 24 | 11 | 13 | 0 | 0 |
| Target tracking | 55 | 22 | 13 | 9 | 13 | 15 |
| Encoder compensation | 65 | 26 | 15 | 11 | 16 | 14 |
| Compensation settings, feedback disabled | 57 | 19 | 14 | 5 | 11 | 16 |
| Target settings, feedback enabled | 61 | 25 | 15 | 10 | 14 | 13 |

The [controller](../../scripts/experimental/tt1515_wrist_servo.py) estimates the lateral crossing and time from one onset camera packet, then uses [TT1065 calibration](../tt1065_rotary_transfer/README.md) and [TT1386 geometry](../tt1386_low_block/README.md) for either wing. As the shoulder and elbow approach their lower limits, the wrist counters 80% of their combined angular error. Roll counters 70% of the pan error. Both corrections include twice the last measured joint increment. The policy reads encoders and current targets at every control. The gripper stays fixed. No stored stroke, simulator query or contact signal enters the action.

In native practice, 32 combinations of tilt, pan lead, roll trim and bend rate were scored with and without compensation. Each fold chose one shared combination per mode using legal awards on all other launches, breaking ties by contacts and then index. The held example and any matching launch ID or measured release were excluded. The resulting settings varied between folds. These historical shots share prior research and overlapping training folds. The comparison measures isolated approaches. It provides no fresh games or evidence about the next return.

[TT1516](../../scripts/experimental/tt1516_servo_reissue.py) repeated all 72 chosen servo trials and compared the direct Python action against 2,074 native commands using the actual joint trace and an independently integrated target. Maximum normalized rate difference was 1.43 × 10⁻¹⁴. [Receipts](summary.json) · [Command check](reissue.json)

## Post hoc retention

[TT1517](../../scripts/experimental/tt1517_servo_retention.py) repeated the [TT1402](../tt1402_prior_memory/README.md) five-neighbor vote with only the 3,170 TT905 and TT994 outcomes, excluding matching launches and releases and omitting the extra seven TT1303 faults. It retained the incumbent unless fewer than three neighbors were legal. Only five right-wing shots triggered. Two tuned policies saved the same three faults with zero prior wins lost, reaching 27/72. Launch 13884 accounted for two saves and 6801 for one. These repeated launches and the tie give little evidence for choosing the servo over the simpler target under this gate. [Vote record](retention.json)

## Reproduction

Use the existing protocol from the repository root. Regenerating the results changes timing fields and dependent hashes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1515_wrist_servo run
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1516_servo_reissue
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1517_servo_retention
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1515_wrist_servo.py
```
