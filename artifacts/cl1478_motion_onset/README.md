# CL1478 · A fast delay estimate helped most when applied partway through the stroke

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/motion_onset.py) · [Checks](../../scripts/continual/motion_onset_score.py) · [Results](results.json) · [Tests](../../tests/test_motion_onset.py)

**No case for using the previous delay at each cue.** Measuring again within each stroke scored 51. Retaining the last estimate earned 29 with no paired wins over the local estimator. Both recovered the exact simulated queue by cycle four on every stroke. A diagnostic with the true delay from the start scored 34.

| Rule | (1,1) | (2,3) | (3,0) | (1,1) again | Total | Median | Contacts | Turns/s | Jerk/speed |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Unchanged duration | 13 2 | 0 1 | 0 1 | 4 1 | 22 | 1 | 28 | 7.01 | 1168 |
| Supplied exact delay | 4 1 | 1 2 | 8 9 | 5 4 | 34 | 4 | 37 | 8.16 | 965 |
| Local onset | 7 1 | 3 3 | 3 9 | 12 13 | 51 | 5 | 54 | 8.67 | 1005 |
| Retained onset | 4 1 | 2 2 | 1 9 | 4 6 | 29 | 3 | 31 | 8.30 | 977 |

Repeat [CL1477](../cl1477_queue_change/README.md) starts and timing, with the same acquired movement and persistent optical learning. The gaze and timing systems receive the delivered public packet, its production stamp, encoders and the player's own targets. Only the diagnostic uses a hidden queue length. At each cue compute the direction of the first requested five-axis step. If it is at least four counts long, watch the next four encoder reads for a displacement of at least three counts and 35% of that step along the direction. Store the index of the first qualifying read minus one. Retain the previous estimate if no lesson was possible. Local starts with zero body delay at every cue.

The detector was explored on [CL1476](../cl1476_timed_intercept/README.md) and CL1477, including these arrivals. It matched 201/203 archived windows. The two exceptions overestimated a zero queue by one. In the active rerun, retained onset was right at 33/37 cues. It revised four times, at the initial start and each change. Local revised 45 times on 59 cues. The first four rates and subsequent compensation therefore usually differed. All timing estimates at cycle four also matched in the two shadow controls.

Local gained 36 returns and lost seven vs the unchanged clock. It prevented both immediate misses and remained +17 after dropping the best paired gain. Against supplied delay the net of +17 dropped to +8 by the same test. The **last two starts alone explain 16 of those 17**. Even with zero command delay, carried optical learning can change outcomes. On 4905 both local and supplied use the same duration for the opening, yet the optical revision at tick 160 encounters different gains after the preceding games. Later trajectories reflect both the current and earlier choices. The reactive opponent answered all 136 legal shots. Local saw 39 multi-attribute changes, 2.30–4.98 m/s. The larger turn rate merits caution even with lower normalized jerk than unchanged.

Use the [staged comparison](../cl1479_staged_timing/README.md) to check timing information specifically. The assumption of a clean encoder onset is particularly weak on [real small movements](../cl1473_desk_bandwidth/README.md). Do not transfer these thresholds to hardware.

Follow [CL1472](../cl1472_table_queue/README.md) with module `motion_onset` and scorer `motion_onset_score`, keeping CL1476–77 histories. The scorer independently projects rounded travel, reconstructs onset and issued commands, and checks the optical history and native proofs. The last field of each decision row is total time deducted minus camera age, hence negative in the unchanged control. Recorded CPU 714.74 s.
