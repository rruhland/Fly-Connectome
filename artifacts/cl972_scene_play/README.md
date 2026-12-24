# CL972 · Does a camera reference still help when the arm has to play?

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/scene_play.py) · [Reconstruction](../../scripts/continual/scene_play_score.py) · [Results](results.json)

**A remembered view helped after a camera move. The combined player failed the movement test.** Across 24 familiar-room drops it gained 11 pairs of active hits and lost one against reset. It also gained seven and lost two against the pooled learner that ignores viewpoint. It had two fewer pairs than the simplest early match. Keep that control in future work.

| Calibration on familiar drops | Hit 2 / through 3 / through 4 | Active / near 16 cm | Median longest / best | Reached eight / live at 8 s | Mean absolute tilt |
|---|---:|---:|---:|---:|---:|
| Registered drift plus gravity | 22 / 16 / 13 | 197 / 97 | 3 / 23 | 8 / 5 | 0.33° |
| Earliest registered drift | 22 / 18 / 11 | 144 / 79 | 2 / 22 | 5 / 4 | 0.37° |
| Registered drift without throw correction | 22 / 16 / 12 | 147 / 75 | 2.5 / 23 | 5 / 5 | 0.42° |
| Registered gravity | 22 / 16 / 9 | 171 / 78 | 2 / 23 | 7 / 5 | 0.36° |
| Pooled drift | 15 / 11 / 7 | 60 / 29 | 1 / 22 | 2 / 1 | 2.13° |
| Reset | 19 / 6 / 0 | 25 / 6 | 1 / 2 | 0 / 0 | 1.88° |

After a camera change alone the combined player got six pairs on eight drops vs one reset. After grip alone three of four vs one. Both changed together four of eight vs three. First visit back to a room three of four vs one. Excluding the largest individual gain still left 150 extra active hits vs reset and 115 vs pooled. Pair gains vs reset by history were 3, 3, 1 and 3. The .83 ball accounted for 180 of 197 hits and 11 of 13 runs through fourth. The .74 ball had similar tilt error (.32° vs .34°) but 17 hits and both missed activations. These are different drops. See [CL960](../cl960_rebound_cross/README.md) for paired physics.

No false recognition on eight unfamiliar-room visits. Combined and reset each got three pairs, ten hits and one missed activation there. Across all 32 attempts, the combined player got 207 hits vs 35 reset, median longest two vs one. Three misses vs four, no newly missed release, no early play and four held descents without play per role. Mean preparation path 1.27° vs zero. Median stop excursion on assigned stops .139° vs .121°. Measured reversals per second 17.50 vs 14.35 (+22%), jerk per speed 647 vs 611. Across 27 common 300 ms openings the learner had 64 measured turns vs 69. [CL975](../cl975_paired_turns/README.md) follows up. Do not adopt this version.

## Boundaries and reproduction

Four fresh simulated histories, eight seconds per drop. A fixed external camera and moving wrist camera during each attempt. Camera moves between attempts affect both lenses. Static textured backgrounds, assumed optics and mechanical resets. Five empty side frames before adjustment. A match aligns the earlier optical lesson to the current scene. Gravity uses earlier optical flight curvature. Each role receives only its own past experience. The combined player averages the available estimates. Reset removes the calibration between drops. All use the same CL952 prior and CL956 within-drop learner with nominal 50 ms delay. Supplied preparation and passive opening contact remain. No claim of table-only transfer or real play.

Reconstruct observations, past lessons, applied pitch, motion and responses per role. Reuse a trajectory only at an identical release and applied preparation. With CL970 dependencies, run `python -m scripts.continual.native_batch scene_play 0 1 2 3` and `python -m scripts.continual.scene_play_score`. Generation and audit used 967.14 Python CPU seconds excluding Node.
