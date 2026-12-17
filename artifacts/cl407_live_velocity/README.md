# CL407 · Live adaptation within a swing survived on new launches

[Plan](PROTOCOL.md) · [Allocation](../tt2420_cl407_roster/allocation.json) · [Live player](../../scripts/continual/live_velocity.py) · [Audit](../../scripts/continual/live_velocity_score.py) · [Results](results.json) · [Tests](../../tests/test_live_velocity.py)

Sixteen new development starts. The allocator screened 2,941 source manifests. The roster and continuations are disjoint in launch IDs and shot fingerprints from the CL349 and CL328 rosters, and the actual 70 demonstrations use none of these IDs. Each role starts with the same 70 demonstrated motions, fixed initial observer and optical trigger. The evaluator applies a hidden scalar error to three velocity channels in the tracking output. Position remains unchanged. The simulator, camera rendering and ball physics are unchanged. The learner sees only the altered velocity. Conditions change every four starts.

The first eleven public packets at and after each cue are used to update the motor during play, with one request per cycle. Thereafter the actor uses a running discrepancy between intended and previously issued rates. It does not consult new optical measurements to reshape the late swing. Outbound motion triggers the old recovery behavior. The reset arm resets only the calibration belief per incoming ball. It retains the original movement memory. Latest interval forgets all previous velocity evidence every cycle.

| Player | ×.90 | ×1.10 | Ordinary | ×.90 again | Total | Median | Zeros | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reset on each offer | 14 | 7 | 13 | 5 | 39 | 2 | 4 | 8 |
| Carry across starts | 8 | 4 | 7 | 5 | 24 | 1 | 5 | 5 |
| Latest interval | 12 | 6 | 2 | 3 | 23 | 1 | 7 | 6 |
| No correction | 1 | 0 | 7 | 0 | 8 | 0 | 12 | 3 |

**Within-swing adaptation passed. Carry failed.** On changed starts alone, reset made 26 legal returns vs 1 uncorrected and 21 using only the latest interval. Removing the best paired game against uncorrected still leaves +18 on changed starts. On all sixteen it made 12 openings vs 4 uncorrected. It made 27 of 39 later offers including 26 to the requested side. Different movements produce different replies. The +16 overall vs latest includes +11 from just the ordinary block. That block was experienced only once. No claim that changing a correct estimate helps.

The first starts of the four blocks yielded 0, 3, 8 and 2 on reset and 0, 2, 2 and 2 on carry. All four players lost the same three openings on 14892, 8395 and 4521. Carry had only one additional opening loss vs reset, on 10556. Both players contacted every opening. The performance difference extends beyond openings. The early scale estimate can be more accurate while the resulting trajectories are worse. Averaging across the different offers each player earned, mean absolute multiplicative error after two updates was .78% carry vs 2.20% reset. This comparison cannot identify the cause of any individual loss. Keep within-swing adaptation as an optical calibration result. The longer memory result in CL406 did not survive.

On altered starts reset and carry each saved eight openings relative to fixed and neither displaced one. Across all conditions reset saved nine and displaced one. Reset returned 3 of 9 low descending balls. The reactive opponent answered 39/39 on this player, all first choices. There were 32 multi-axis changes and 15 repeated changes. Lateral range −.295 to .444 m, pace 2.31 to 5.30 m/s, angle −17.62 to 21.95 degrees and spin magnitude 9.45 to 53.56 rad/s. This sample cannot establish 99% reliability or full coverage.

On reset, 550 updates and 605 early readouts had p99 policy time 2.581 ms during the readouts with a 318.325 ms outlier nine ticks into an active movement. Camera plus policy had 892 late cycles of 6,053 at 60 Hz and p99 42.067 ms. Simulation waits for the commands. Live play here means closed-loop simulation, with no hardware or real-time claim.

**Reproduction.** The single-use allocator was `python -m scripts.continual.live_velocity_deck`. Preserve its stored allocation. Under CL161 settings run `python -m scripts.continual.native_batch live_velocity 0 1 2 3`, repeat with slots 4–7 and run `python -m scripts.continual.live_velocity_score`. All 64 games had exact public command reconstruction and independent feed and native event replay. The scorer checked every calibration trace against CL406 and compared the resulting active rates with the actual issued prefix. 561.03 worker CPU seconds, 141.64 and 98.49 seconds elapsed.
