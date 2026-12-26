# CL1188 · Can the same learner handle a higher or lower hand?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/release_span.py) · [Verification](../../scripts/continual/release_span_score.py) · [Results](results.json) · [Camera check](../cl1189_held_frame/README.md)

**Height affected both available time and the chance of seeing a release.** Use [CL1186 measured](../cl1186_grip_pose_play/README.md) throughout. Shift the hand and ball together from the start. Heights are ball center coordinates above the model origin. The moving face, radius and initial mounting change actual clearance. On the four first offers each player received identical empty calibration data and preparation. Subsequent experience and movement diverge within each history. No height labels enter the policy.

| Height mm | Starts / 32 | Median lead ms | First drops with powered second / 4 | Second contacts | Powered seconds / pairs | Hits | Median / best |
|---|---:|---:|---:|---:|---:|---:|---:|
| 172 or 199 | 30 | 27.5 | 4 | 31 | 18 / 0 | 18 | 1 / 1 |
| 232 or 259 | 30 | 59.2 | 4 | 30 | 20 / 4 | 25 | 1 / 3 |
| 292 or 319 | 18 | 80.0 | 2 | 29 | 9 / 2 | 13 | 0 / 3 |

Lead is measured from start to first physical contact on activated offers. Passive contacts can occur on missed starts. Before release there were 401, 401 and 264 paired ball and paddle marks out of 420 side reads in the three bands. Wrist detections stayed at 410. The highest band lost 12 starts, including two first drops. Eleven of its 14 missed starts had no held side ball despite a visible paddle and wrist detection. Two had a ball too near the top for the edge check. The lowest band lost hits in all four installations, lost four previously powered seconds, and increased matched rapid turns from 2.04 to 2.87/s. The higher band lost eleven powered seconds, with rapid turns 2.30 vs 3.11/s on the smaller matched set. No sustained preparation flags or active held descents.

The weakest ball earned zero hits at every height. Across its eight second contacts per band including missed starts, median measured / required upward speed in mm/s was 67 / 276, 103 / 220 and 63 / 183. The [optimistic minimum](../cl1084_short_energy/README.md) uses simulated contact geometry for evaluation only. The middle height's advantage combines visibility, lead and mechanics. This test provides no universal release height for hardware.

Run `python -m scripts.continual.native_batch release_span 0 1 2 3` and `python -m scripts.continual.release_span_score`. First launch stopped before play on a field name collision with a method. Renamed the simulation offset. Completed Python CPU 296.22 seconds generation and 76.89 verification.
