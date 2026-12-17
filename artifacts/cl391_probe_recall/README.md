# CL391 · Remembered sensory corrections help over a short reading but miss the control comparison

[Plan](PROTOCOL.md) · [Memory](../../scripts/continual/probe_recall.py) · [Native probes](../../scripts/continual/probe_recall_capture.py) · [Table trials](../../scripts/continual/probe_recall_trials.py) · [Scorer](../../scripts/continual/probe_recall_score.py) · [Evidence](results.json.gz)

Use the same CL390 ordinary practice to learn a four-tick inverse and a 32-tick inverse. One start in four supplies the longer response. Add the difference between its two estimates to a permanent memory indexed by the first four encoder readings. Query the memory on subsequent short probes. Two unfamiliar nonorthogonal changes and an ordinary setting alternate every two launches. Changed settings also have small continuous gain variation. The order and settings are hidden from the learner. No reward writes in this screen.

Use the CL384 frozen median from 24 and 19 disjoint playable opening cards, excluding previous CL324 launches. Separate calibration movements using a common starting pose precede use of the estimated map on captured simulation states. All 86 probes passed sampling checks and each pair had identical initial readings. Entries below are legal / stable under both ±1 mm. The first two columns include the short probe immediately following a full measurement in the same two-launch block. The second pair excludes those cases. These latter exploratory counts are a stricter test of recurrence.

| Controller | Changed A (12) | Changed B (9) | After intervening settings A (8) | After intervening settings B (5) |
|---|---:|---:|---:|---:|
| Soft recall | 9 / 7 | 6 / 3 | 7 / 6 | 2 / 1 |
| Nearest | 9 / 6 | 6 / 2 | 7 / 5 | 2 / 1 |
| Only current short reading | 8 / 5 | 3 / 2 | 7 / 5 | 1 / 1 |
| Latest residual | 5 / 4 | 5 / 2 | 4 / 3 | 1 / 1 |
| No correction | 9 / 4 | 3 / 2 | 7 / 4 | 1 / 1 |
| Always long | 9 / 7 | 5 / 3 | 7 / 6 | 1 / 1 |
| True mapping | 11 / 9 | 7 / 4 | 8 / 7 | 3 / 2 |

Against short only, soft recall saved two and displaced one in A and saved three without loss in B. With one earlier full measurement of the relevant condition the net gains were zero and three. Ordinary comparisons preserved all 7/8 and 5/6 baseline wins. The main comparison failed against no correction in A. The full sequence readout left room for improvement relative to the true mapping. No soft weighting advantage or unobserved changed short-first condition. One exploratory stricter gain after intervening settings across the two panels. No distance tuning. The different CL390 case warrants a live check under a single initial calibration.

Run `python -m scripts.continual.native_batch probe_recall_capture 0 1`, repeat with `probe_recall_trials`, then `python -m scripts.continual.probe_recall_score`. 749 strike branches, 46.89 and 26.74 worker CPU seconds, 34.34 and 25.29 s elapsed respectively. Soft memory read and write p99 .196 ms, excluding the movement, rendering and perception.
