# Better median wrist estimates, mixed play

[The new wrist tracker](../tt1372_plane_review/README.md) improved median accuracy on two sets of historical first deliveries. On the second set the worst position errors grew, and both players earned four returns. The tracker remains experimental.

## How the games were paired

All games used the same corrected TT1057 assembly, 134° wrist, learned TT1110 calibration, TT478 opponent and TT937 motor rule. Observations during play were 30 Hz wrist RGB, 60 Hz encoders and reference, and public score events. The motor retained its normal updates during each game. An opponent miss triggered another point. The count excludes the opening serve. A plus sign means play stopped at two paid legal returns. The other games ended on a real arm fault.

[TT1373](../tt1373_plane_play/protocol.json) revisited the four TT1170 assignments and restored the corresponding original pregame memory for each. Both camera poses had already been inspected in the [fixed-trajectory comparison](../tt1372_plane_review/README.md). The previous tracker results come from TT1170 and TT1349. [TT1374](protocol.json) then fixed the practiced TT1348 posture, restored the default TT937 checkpoint for every game and used different historical assignments 5–8 from TT1054. The tracker and both test protocols were pinned before their respective runs.

| Assignments in order | Waiting pose | Previous tracker | TT1371 |
|---|---|---|---|
| 5591, 12188, 11025, 6014 | Original | 0, 1, 1, 0 | 0, 2+, 1, 0 |
| Same four | Practiced | 1, 1, 1, 0 | 1, 1, 2+, 0 |
| 4830, 13355, 6910, 13260 | Practiced | 2+, 2+, 0, 0 | 0, 2+, 2+, 0 |

Each of the first two comparisons has four complete previous games and three complete TT1371 games. The second roster has two complete games and two censored games per tracker. The last comparison trades one recovered opening for one lost opening. None of these samples establishes a long-streak gain.

## Identical first ball flights

The audit checks that opening events match and that native ball position and velocity agree exactly at every compared control tick before first contact. The player's arm and resulting RGB can differ. Error columns use only ticks with estimates from both players. Coverage includes all matched incoming ticks.

| Roster and pose | Coverage, previous → TT1371 | Common ticks | Median position, mm | 90th percentile, mm | Median velocity, m/s |
|---|---:|---:|---:|---:|---:|
| TT1170 original | 55 → 55 of 70 | 55 | 13.23 → 9.36 | 48.03 → 26.62 | 0.140 → 0.079 |
| TT1170 practiced | 67 → 70 of 70 | 67 | 20.54 → 7.93 | 61.86 → 21.04 | 0.319 → 0.088 |
| TT1054 practiced | 56 → 63 of 71 | 56 | 29.15 → 13.77 | 95.55 → 126.97 | 0.344 → 0.261 |

The TT1054 common ticks are unevenly distributed across the four launches, with 18, 18, 1 and 19 respectively. The newly successful 6910 supplied just one common tick. The high errors on 13260 merit further work. On its 19 common ticks, the 90th percentile position error increased from 125 to 221 mm. Both players missed.

[TT1373 summary](../tt1373_plane_play/summary.json) · [TT1374 summary](summary.json) · [Replay record](replay.json)

[The audit](../../scripts/experimental/tt1374_plane_audit.py) recounted legal awards and checked command bounds, initial memory, optics, hardware and paired first flights. Native command replay of the 16 new games reproduced all 2,846 control intervals, RGB hashes, grader ball states, events and placement digests. This verifies recorded commands against the simulator. Real hardware and real-time latency remain untested.

Run the saved checks from the repository root.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 0 .venv/bin/python -m pytest -q tests/test_tt1371_wrist_planes.py
```

To rerender the 16 new games and regenerate both summaries, run `taskset -c 0 .venv/bin/python -m scripts.experimental.tt1374_plane_audit replay`. The tracker class `WristPlanes` in [TT1371](../../scripts/experimental/tt1371_wrist_planes.py) has the TT1052 wrist-only interface. Construct it per point with nominal optics and the learned registration. No existing player defaults have changed.
