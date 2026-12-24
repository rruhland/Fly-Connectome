# CL909 · The new stroke raised the median from two to four, then five with optical feedback

[Protocol](PROTOCOL.md) · [Fresh allocation](../tt2427_cl909_roster/allocation.json) · [Player](../../scripts/continual/intercept_games.py) · [Verification](../../scripts/continual/intercept_games_score.py) · [Results](results.json) · [Tests](../../tests/test_free_intercept.py)

**On 24 fresh complete starts, carried optical feedback returned 159 shots with no immediate faults.** The original rolling player returned 69 on the same starts. Both used direct joint commands and a public incoming forecast. The best streak was 19, shared by all three versions of the acquired movement. No median-30 or 100-return achievement. This is one roster with a fixed simulator body and cameras.

| Controller | Returns | Median | Best | Zeros | First / second twelve |
|---|---:|---:|---:|---:|---:|
| CL486 rolling | 69 | 2 | 9 | 0 | 35 / 34 |
| Acquired movement alone | 123 | 4 | 19 | 0 | 53 / 70 |
| Acquired and fixed revision gain | 144 | 5 | 19 | 0 | 60 / 84 |
| Acquired and carried revision gain | 159 | 5 | 19 | 0 | 73 / 86 |

The initial-only motor lengthened 13 games and shortened seven versus rolling. The gain of 54 remained 38 after removing the largest advantage. Adding continual optical revision helped ten games and shortened none relative to initial-only. Against fixed gain, carry helped four games and shortened three. Its 15 extra returns fell to eight without the largest gain. Both prespecified gates passed. The fixed gain already achieved median five. [CL911](../cl911_intercept_reset/README.md) isolates how much depends on previous games. Changing one movement also changes subsequent opponent deliveries and learning opportunities. These are paired starts rather than identical later trajectories.

## Where learning occurs

The player uses [CL908](../cl908_intercept_memory/README.md) demonstrations trained with a joint travel estimate from previous play. A local regression reads five integrated joint movements, five rates and timing, then a smooth decoder supplies the joint commands. This player ignores the alternating placement request. The earlier rolling player uses a learned placement preference. These players test whole motors and cannot isolate the effect of placement alone.

The CL486 optical update compares the initial forecast to a later one four cycles into the stroke. With at most four consecutive incoming readings at the cue, a reliability weight and a shared scalar gain modulate the revision. Recompute the remaining movements and spread the missed initial displacement over the next four controls. Later incoming evidence can update the gain before success or failure, including on a missed shot. A separate prefix regression reconstructed every gain. The movement bank and travel prior remain unchanged. The forecast, decision cue, readiness and return to the initial reference still have task-specific assistance. There is no solver at play time.

## Motion audit

| Controller | Full-game joint travel/s | Reversals/s | RMS jerk / RMS speed (1/s²) | Median stroke peak jerk (rad/s³) | Recovery peak median |
|---|---:|---:|---:|---:|---:|
| Rolling | 2.70 | 8.11 | 1073 | 6044 | 10116 |
| Initial | 3.06 | 7.70 | 930 | 4523 | 9295 |
| Unit | 3.10 | 7.61 | 921 | 4575 | 9295 |
| Carry | 3.13 | 7.68 | 922 | 4674 | 9478 |

Full-game statistics average over games at 60 Hz. Count joint reversals when both displacements exceed .001 rad. Peak jerk is the maximum norm of third differences within each stroke or the first 24 recovery cycles, scaled to seconds. Median peaks improved, but the largest recovery peak increased from 14,872 to 15,474 rad/s³. Recovery remains abrupt. Longer rallies required more movement per second. A lower normalized jerk does not establish smooth operation on real servos.

## Game coverage and replay

Every game ended on an arm fault. The reactive opponent answered all 495 legal returns across four players. Carry faced 159 replies, with 122 changes across multiple dimensions and 77 repeated changes. Lateral bounce varied from −.335 to +.353 m, depth .406 to 1.297 m, incoming pace 2.30 to 5.53 m/s, angle −22.2° to +13.1° and spin magnitude 7.44 to 54.54 rad/s. Carry used no alternative opponent selection and rolling used one. This roster cannot prove 99% population reliability or coverage of the entire reachable area. Twelve carry faults touched the paddle and twelve did not. Seven games ended on fixture contact, a priority for the next audit.

Only 18 of 183 carry approaches triggered a command revision. Policy latency p99 was 1.04 ms, with two of 19,302 calls over 16.67 ms. The concurrent simulation loop including camera processing exceeded that deadline 2,835 times, p99 37.30 ms. Replay verifies simulated performance and says little about timing on the user's rig.

All 96 full games passed public command reissue and independent native replay including event, placement and count checks. Opponent misses preserve the count and another serve adds zero. Keep the committed allocation and CL908 bank in a disposable checkout, with the CL907 environment and camera dependencies. Recorded CPU 1,979.78 seconds.

```sh
python -m scripts.continual.native_batch intercept_games 0 1 2 3
python -m scripts.continual.native_batch intercept_games 4 5 6 7
python -m scripts.continual.intercept_games_score
```
