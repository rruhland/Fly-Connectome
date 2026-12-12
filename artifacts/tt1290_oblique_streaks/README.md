# Left and wrist cameras on fresh TT478 starts

**The revised tracker earned 56 returns versus 35 with the original camera processing.** The median rose from 5.5 to 9. Neither player lost an opening. Both completed all six games.

| Measured start | Request group | Original | Revised |
|---|---|---:|---:|
| 11021 | Compact | 5 | 1 |
| 4104 | Lateral | 6 | 6 |
| 10104 | Compact | [9](common134-02.json.gz) | 15 |
| 14043 | Lateral | 9 | 5 |
| 8230 | Compact | 3 | [17](oblique-04.json.gz) |
| 6614 | Lateral | 3 | 12 |

The revised tracker scored higher on three starts, lower on two and tied once. The first four favored the original player 29 to 27. The last two favored the revised player 29 to 6. Compact requests accounted for 33 versus 17 returns and lateral requests for 23 versus 18. These are assignment groups. The partner can change the incoming ball after each response, and the players carry different motor experience after their first game.

The revised player met the stated median, total and zero-loss targets. The result rests heavily on two starts in a six-game simulation. It establishes neither broad-opponent performance nor reliability on a real arm.

## Comparison

The original [TT1150 player](../../scripts/experimental/so101_shared_camera.py) and [TT1265](../../scripts/experimental/tt1265_oblique.py) use the same 134° gripper lens, fixed left camera, longer paddle neck and frozen TT1110 orientation. TT1265 accepts elongated images of the ball near the edge of the wrist view when the projected outline fits in frame. When the two views fail to give a position, it can use the left image with a short forecast around the bounce. The historical [TT1266 pilot](../tt1266_oblique_pilot/summary.json) reduced median position error from 6.92 to 3.89 mm on the same command histories. It also improved live returns from 23 to 25 over eight games capped at four. Both improvements were required to start this uncapped comparison.

The [allocation](protocol.json) used the TT1126 registry and 2,532 source files including earlier TT1255 assignments. Six measured starts alternate compact and lateral requests. Sixteen additional serves were reserved for interruptions. Both players start with the same TT937 motor and carry independent learning histories across assignments. They receive synchronized native RGB at 30 Hz, encoders and references at 60 Hz and public awards and faults. The evaluator records physical events separately. Opening serves receive no credit. The TT462 count survives partner misses and ends only on an actual missed delivery. Each player stops after four games if it has at least three zeros or its median is below two.

[Allocation sources](sources.json.gz) · [Runner](../../scripts/experimental/tt1290_oblique_streaks.py) · [Physical replay](../tt1291_oblique_witness/README.md) · [Tests](../../tests/test_tt1290_oblique_streaks.py)

## Reproduce

The enrolled runner checks and reuses completed game files. The witness reissues their commands independently. Run from the repository root with one worker.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1290_oblique_streaks run
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1291_oblique_witness replay report
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1290_oblique_streaks.py
```
