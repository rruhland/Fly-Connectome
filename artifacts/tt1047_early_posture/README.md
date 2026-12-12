# Preparing the arm for a moving handoff

A learned posture and joint velocity at control six saved **five misses and lost one win** on 45 historical TT957 approaches. The referee reproduced all 45 prior awards. [TT1048](../tt1048_preparation_transfer/README.md) tests transfer with a trigger available at onset.

| Target for the first six controls | Legal of 45 | Saved | Spoiled |
|---|---:|---:|---:|
| Original drive | 28 | 0 | 0 |
| Joint angles | 30 | 5 | 3 |
| Joint angles and increments | 32 | 5 | 1 |
| Also track reference error | 31 | 6 | 3 |

[TT1046](../tt1046_clock_support/README.md) found that the position of the projected crossing identified many failures even at movement onset. [Mülling et al.](https://www.ias.informatik.tu-darmstadt.de/uploads/Publications/Muelling_IJRR_2013.pdf) and [DFKI's implementation](https://github.com/dfki-ric/movement_primitives/blob/main/movement_primitives/dmp/_dmp_with_final_velocity.py) motivated specifying both angle and velocity at the end of preparation. This test uses the existing learned joint response for the inverse.

1. Remove every launch in the [TT1037](../tt1037_practice_cuts/summary.json) evaluation set from [TT1005](../tt1005_stroke_observations/README.md). That leaves 3,085 paid examples.
2. At the public onset read the projected incoming flight, joint positions, changes since the previous reading and reference errors. Fit a local linear prediction on the closest 64 examples. The targets are the next six controls' total change in joint angles, the final one-control increment and the final reference error.
3. Predict the state six controls into a single ordinary movement from the current sight. Solve one bounded least-squares problem for rate changes toward the learned target. Convert these to changes of the feedback drive. Starting at +6 leave the drive unchanged. The existing encoder feedback remains active throughout.

The fixed test of motor authority requested positive and negative changes of 0.10 radians or 0.030 radians per control on each of the five joints. Some such intervention saved eight of the 17 faults. Some intervention also spoiled 16 of the 28 original wins. The best single intervention earned 29.

The 45 approaches were selected using camera information at +6. The policy can compute the change from the first sight, but cannot know at onset whether an approach belongs to this set. The rehearsal adds changes to the drive reconstructed from the original signed commands. It updates encoder feedback in simulation and holds the original drive history fixed beyond the preparation. A live camera controller can produce a different finish. These counts are historical single-response evidence.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt1047_early_posture.py) · [Tests](../../tests/test_tt1047_early_posture.py)

Run `python -m scripts.experimental.tt1047_early_posture run`.
