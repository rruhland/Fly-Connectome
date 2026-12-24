# CL914 · Optical memory helped five starts, median three on fresh launches

[Protocol](PROTOCOL.md) · [Roster](../tt2428_cl914_roster/allocation.json) · [Player](../../scripts/continual/stroke_replication.py) · [Independent replay](../../scripts/continual/stroke_replication_replay.py) · [Audit](../../scripts/continual/stroke_replication_score.py) · [Results](results.json) · [Tests](../../tests/test_stroke_replication.py)

**The median of five on [CL909](../cl909_intercept_games/README.md) did not replicate.** The same learner made 113 legal returns with zero immediate failures across 24 new complete games. It learned how strongly to trust an early optical revision from later observations, including on missed shots. A single scalar survives a fault. All four players share the same acquired CL908 motor, assisted forecast, cue and recovery. The placement request is ignored. The final two players started with the gain .94832 learned from 183 CL909 approaches. Continuing retained its accumulated evidence.

| History | Total | Median | Best | Zeros | First / second 12 | Revised strokes |
|---|---:|---:|---:|---:|---:|---:|
| Empty at every start | 95 | 3 | 11 | 0 | 32 / 63 | 6 |
| Empty once, carry | 113 | 3 | 14 | 0 | 37 / 76 | 12 |
| Practiced and fixed | 105 | 3 | 11 | 0 | 26 / 79 | 10 |
| Practiced and continuing | 111 | 3 | 17 | 0 | 30 / 81 | 9 |

Only seven launches produced any different commands between roles. Carry lengthened five games and shortened none compared with resetting. Its advantage of 18 was still 12 after removing the best paired gain. Continuing against fixed gained six across two longer and two shorter games, falling to zero after dropping the largest gain. Continuing against cold carry lost two and cold carry against fixed gained eight, falling to −3 after removing the best. Only carry against reset passed the paired test. The high second half also appears with a fixed gain. Launch order can mimic a learning curve. Later incoming shots depend on the preceding rally.

## Where the learner has no influence

A [retrospective check](../../tests/test_stroke_replication.py) found 11 games ending with one or two returns, against just three on CL909. In ten of those 11 the optical update never changed a command. Across all faults, 21 of 24 had more than four consecutive inward readings at the decision and were excluded from revision by design. CL909 had 20 of 24. The last available gain on the fresh carry run was .946, already close to the practiced value. More gain tuning looks unlikely to repair the typical short game.

On follow-ups forecast below 1 m and descending faster than .7 m/s at the cue plane, carry returned one of 12 here and three of 12 on CL909. This is a descriptive slice of visited shots. The two players saw different histories. The threshold does not establish reachability or explain every failure. Thirteen faults missed the paddle and 11 touched it. Three ended on camera-foot contact. [CL915](../cl915_mount_clearance/README.md) examines a similar earlier cluster.

## Verification and limits

The reactive opponent answered all 424 legal returns over the four roles with no alternative selections. Carry saw 86 multi-dimensional changes among 113 replies and 59 repeated changes. Bounce x covered −.292 to +.264 m, depth .369 to 1.287 m, pace 2.33 to 5.33 m/s, angle −17.93° to +24.29° and spin magnitude 4.76 to 61.57 rad/s. This samples a single simulated body and environment. Population reliability and full reach coverage remain open. Carry policy p99 was 1.06 ms with no 60 Hz misses. The concurrent camera loop missed 2,176 of 14,490 deadlines, p99 36.62 ms.

Reissued all 96 games and reconstructed each gain from the observation prefix. Replayed 45 unique physical trajectories covering 31,220 steps, sharing proofs only when all recorded physical fields matched, excluding timing. Every game ran to arm failure. Opponent misses preserve the streak and serves add zero. Recorded play, replay and scoring used 1,385.08 CPU seconds. Reproduce with the committed roster and CL908 bank in a disposable checkout using the CL907 environment. Regenerating the roster would change its allocation history.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m scripts.continual.native_batch stroke_replication 0 1 2 3
python -m scripts.continual.native_batch stroke_replication_replay 0 1 2 3
python -m scripts.continual.stroke_replication_score
```
