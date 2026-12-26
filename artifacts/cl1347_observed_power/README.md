# CL1347 · Does the motion visible after the second low measure lift?

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/observed_power.py) · [Validation](../../scripts/continual/observed_power_score.py) · [Results](results.json)

**Reject visible separation as a direct learning reward.** Over 192 simulated releases, 186 observations were usable, including all 140 powered second contacts. Only 20 were recognized. No false positive. In the four paired comparisons it recognized none of 16 changes in success and called 14 changes when physical success was unchanged. The comparisons reuse the same releases.

Use [Ready v3 format](../cl1292_ready_report/README.md) on CL1336 initial, CL1339 and the two preparations in each of CL1343 and CL1346. Detect the second low retrospectively in camera gap. Scale subsequent gap change in a 160 ms window by held radius and add vertical arm travel from the same low. Estimate height with a local linear projection of measured pitch joints. Estimate vertical speed over ±33 ms around that low. Require rise ≥45 mm and speed >50 mm/s. Reserve simulator contact data for grading. Comparing only the first powered opportunity after the drop excludes pair follow-ups.

The mean absolute rise error was 19.95 mm with 40 ms delay. With 10 or 70 ms delay, only three or 53 true powered contacts respectively were recognized. Measuring gap alone at nominal timing recognized 13. For the eight Desk 65 records the central estimates of apparent rise were 5–33 mm. They lack matched ground truth. Camera timing, perspective, unobserved flex and incomplete exposure of the turning point all matter. [CL1348](../cl1348_arc_crossing/README.md) estimates motion between samples.

Run `python -m scripts.continual.observed_power_score` with the public Git object available. CPU 2.00 s.
