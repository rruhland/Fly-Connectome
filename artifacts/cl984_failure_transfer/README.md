# CL984 · What did a bad drop teach the arm?

[Protocol](PROTOCOL.md) · [Play](../../scripts/continual/failure_transfer.py) · [Reconstruction](../../scripts/continual/failure_transfer_score.py) · [Results](results.json)

**After 12 unsuccessful first attempts, using the optical lesson gave eight successful second attempts vs five without it. All three additional successes followed a single active hit.** On the one activated attempt with no active hits a usable observation gave no gain. Neither missed activation left a usable lesson. The play screen passed but the arm reversed too often.

Every pair starts with an empty wrist memory. First attempts produced 12 successes, eight through fourth and 50 active hits. For success the second and third contacts must each have upward face speed above 50 mm/s and rise at least 45 mm. The opening contact is passive. Each second attempt has a new grip angle and placement, external camera and background, opposite .74 / .83 ball response, changed blade flexibility and changed disturbance. The wrist mount stays with the arm. There are four families of six independent pairs. Two-second cutoff, also four held descents per role.

| First attempt | Pairs of drops | Matched lessons | Second successes, learned / fixed | Through fourth | Active hits |
|---|---:|---:|---:|---:|---:|
| Missed activation | 2 | 0 | 2 / 2 | 1 / 1 | 7 / 7 |
| Activated with zero active hits | 1 | 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| One active hit | 9 | 9 | 6 / 3 | 5 / 1 | 28 / 15 |
| Successful | 12 | 12 | 9 / 5 | 8 / 1 | 36 / 15 |
| All | 24 | 22 | 17 / 10 | 14 / 3 | 71 / 37 |

Use only wrist appearance, earlier public flight drift corrected for incoming motion, and issued preparation for [CL982](../cl982_grip_pivot/README.md) relative retrieval. The learner never sees the success label. Select the appropriate recorded branch **after evaluation** to measure the effect of discarding lessons. With only success lessons retained, 14 successes and 58 active hits. With only failure lessons, 13 and 50. No approximation of later history is needed because the comparison stops at the second drop.

No pair or active total declined on any start. Across families the extra hits after failures were 0, 4, 5, 4. Remove the best single gain and nine remain. Across all starts 30 extra remain after trimming. For .74 probes there were nine pairs vs five fixed and 31 hits vs 16. For .83 there were eight vs five and 40 vs 21. Median longest 3.5 vs one. Mean absolute tilt .29° vs 1.32°. Two missed activations on second drops per arm, no new misses, early starts or held motion.

## Why the complete screen failed

At matched durations over 22 common activations (23.20 s each), measured reversals were 15.78 vs 14.31/s, up 10.24%, just over the 10% ceiling. Median jerk/speed was 605 vs 614. Rapid turns within 100 ms rose from 1.51 to 2.33/s. On full paired runs 3.29 vs 1.51/s. Roll accounted for 15 of 34 extra turns in matched windows. [CL985](../cl985_roll_gap/README.md) tests changing that control.

All experiments use two simulated cameras, assisted preparation, CL952 body adaptation and CL956 steering. This is a controlled one-lesson test. It cannot demonstrate continuing improvements over many updates or physical readiness. Reconstruct both public histories and commands before grading. With CL983 dependencies run `python -m scripts.continual.native_batch failure_transfer 0 1 2 3` then `python -m scripts.continual.failure_transfer_score`. Generation and reconstruction took 343.70 Python CPU seconds excluding Node.
