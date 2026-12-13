# Wrist-only timing and a return to the table

## What transfers on the first drop?

[TT2380](protocol.json) assigned four new simulated releases before play. Gravity ranged from 0.88 to 1.11 times nominal. Ball mass, drag, actuation, contact and airflow varied. The controller got the wrist image, encoders and joint references. Every role used the TT2256 fixture calibration on the corrected 134° assembly, TT2342 depth response and an assumed initial rebound of 0.8. The task and control law were explicitly supplied. Each trial started with no bounce experience. These are simulations.

Table timing uses the phase of the [TT1970](../tt1970_wrist_chain/protocol.json) motor response learned from table practice. For this arm and movement it predicts 61.24 ms of lead. The fixed comparator uses three control ticks. Frozen retains the reactive controller with table lead, holding tilt, gravity and height response updates fixed.

| First drop | AM | AN | AO | AP | At least 30 | First-rise MAE |
|---|---:|---:|---:|---:|---:|---:|
| Table lead | 35 | 38 | 35 | 38 | 4 | 11.21 mm |
| Fixed 50 ms | 34 | 38 | 35 | 38 | 4 | 9.49 mm |
| Zero lead | 34 | 38 | 35 | 18 | 3 | 44.93 mm |
| Table lead frozen | 9 drop | 39 | 34 | 26 drop | 2 | 11.21 mm |

[TT2381](../tt2381_timing_audit/summary.json) reconstructed 10,770 public commands, checked actuator trace digests and recounted verified consecutive flights from release. Minimum checked clearance exceeded 2.4 mm. MAE measures mean absolute error from a 120 mm first rise. Zero lead on AP earned 37 awards with a break after 18. All trials reached the 12 s cutoff except two frozen losses to the handle. Counts at cutoff are censored.

The timing controls first changed commands before contact. Freezing updates changed commands after contact. The two-run criterion passed for within-drop learning. The advantage over zero lead was one run, below criterion. Fixed lead matched the table model on thirties and had slightly lower first-rise error. This limits what [TT2348](../tt2340_wrist_drops/README.md) can establish about transfer from table tennis.

## Do the two wrist skills survive switching?

[TT2382](../tt2382_wrist_revisit/protocol.json) reconstructed each table-timed drop's updates from saved public observations while an earlier table checkpoint was resident. Each pair used one of the four previously successful TT2256 wrist-only games. These historical games replayed live with the same attachment, limits, registration and wrist camera. All 3,529 commands matched, including 32 legal returns. The full games matched their archives under canonical JSON, including image digests, events and final memory. The first comparison stopped on a difference between native event tuples and their JSON arrays. No second drops were run until the comparison was fixed. These were independent table checkpoints with an explicit task switch and separate memories. The comparison checks interference on prior wins. It cannot show improved table play.

After each table game a new release in the same hidden conditions compared retaining the first drop's gravity, response, bias and update count with resetting them. Each controller started a new observation history and updated within the drop. No profile identifiers were passed to the learner. The table encoder model uses estimated gravity to set the oscillation frequency, so the resulting lead varies slightly on carry. [TT2383](../tt2383_revisit_audit/summary.json) checked the resulting delay, all 4,538 bounce actions, independent scores and retained table checkpoint.

| Pair | Table returns | Carry flights | Reset flights | First rise carry / reset |
|---|---:|---:|---:|---:|
| AM | 3 | 34 | 3 rim or underside | 192.8 / 166.3 mm |
| AN | 3 | 19 drop | 38 | 148.3 / 129.6 mm |
| AO | 6 | 34 | 21 rim or underside | 174.1 / 138.7 mm |
| AP | 20 | 38 | 38 | 154.4 / 153.4 mm |

Carry reached thirty on three releases versus two, losing AN. First-rise error increased on all four, from 27.00 mm on average to 47.39 mm. Carry averaged 26.22 mm error over the first five rises. Reset lacked five consecutive awards on AM. The faster adaptation criterion failed. The estimate at the end of a long rally may compensate for a repeated swing rather than a first falling ball. Test that hypothesis separately before retaining it for a new release.

## Reproduction

Use the repository virtual environment, PYTHONPATH=.:src, MUJOCO_GL=egl and one thread each for OpenBLAS, OpenMP and LP. Start from a clean output tree and invoke each module with python -m scripts.experimental followed by a dot and the module name. Run each study with design once then run SLOT for slots 0 through 3 in separate processes.

1. tt2380_wrist_timing followed by tt2381_timing_audit without arguments.
2. tt2382_wrist_revisit followed by tt2383_revisit_audit without arguments.

[Regression tests](../../tests/test_tt2380_wrist_timing.py) verify the saved observations and decisions.
