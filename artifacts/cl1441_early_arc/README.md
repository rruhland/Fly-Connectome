# CL1441 · Two side marks warned of five edge exits on the livelier surface

[Protocol](PROTOCOL.md) · [Follow-up](FOLLOWUP.md) · [Reader](../../scripts/continual/early_arc.py) · [Results](results.json) · [Tests](../../tests/test_early_arc.py)

**Keep the lateral warning as a diagnostic. Stop the proposed speed estimate.** On [CL1434](../cl1434_lively_surface/README.md), projecting the first observed lateral motion after the third strike flagged all five escapes. Holding the latest observed position flagged one. The previous joint reference gave a poor estimate of the height of the next strike. On a separate history, even two side marks usually took too long.

## When the ball returned

Count a powered pair from contacts two and three. Timely means at least two 30 Hz exchanges before contact four by both predicted and actual time. The ordinary optical label is an independent comparator. Timing and speed errors are mean absolute errors on timely touches for the two-mark reference estimate. Carry reuses the speed estimated on the preceding arc.

| History | Pairs | Timely / touches | ≥3 exchanges | Timely labels | Time (ms) | Speed / carry (m/s) |
|---|---:|---:|---:|---:|---:|---:|
| CL1434 vision | 13 | 7/8 | 6 | 6 | 22.7 | .154 / .089 |
| CL1434 frozen | 12 | 7/8 | 6 | 6 | 21.9 | .108 / .135 |
| [CL1420](../cl1420_as_placed/README.md) vision | 7 | 3/6 | 1 | 2 | 12.2 | .072 / .134 |
| CL1420 frozen | 4 | 2/3 | 0 | 1 | 15.2 | .089 / .168 |

On the seven timely CL1434 vision touches, the estimate called all four slower returns and missed all three faster ones. The current encoder pose gave .079 m/s error. A static plane gave .053 m/s and 12.6 ms, identifying two of three faster returns. Median actual lead on all eight touches was 4.23 exchanges vs 3.23 for three marks or the existing label. Frozen triple 142030 had 4.15 exchanges of actual lead and 4.96 predicted. The ordinary label arrived two exchanges later.

## When the ball escaped

- The public warning required at least two predicted exchanges and an along-handle offset beyond 76 mm. CL1434 vision flagged 142016, 142028, 142030, 142034 and 142035. All five projections were negative, 92–192 mm in magnitude. Four came from room 3. Frozen flagged four of four escapes. Neither generated a warning on a touch or unpowered drop. On timely vision exits, lateral velocity error was .030 m/s versus .319 m/s mean absolute speed.
- The archive omits the missed crossing time. Relative to an **equal-height ballistic return** all five vision warnings had at least two exchanges of nominal lead and four had three. Actual lead and the ability to avert a miss remain unknown.
- CL1420 had one escape per policy. The reference missed both warnings. The static plane caught the vision exit only. Static gave 5/6 timely vision touches with .130 m/s error vs .163 carry. The speed comparisons use different subsets when predicted deadlines change.

## Earlier evidence and its limits

Count turns from a falling to a rising ball using only delivered vertical differences. Fit gravity and lateral drift from the turn mark and its successor. Project a descending crossing over the last issued reference, current encoders or stationary pose. The predictor sees neither the flight counter nor the motor's period. Contact records identify powered pairs and grade predictions afterward. All four primary histories produced a reference forecast on every pair and none outside pairs. Each replay has 32 releases and four inactive holds. These are matched development offers.

The [secondary check](FOLLOWUP.md) kept the static comparator fixed on [CL1419](../cl1419_untouched/README.md), a disjoint history. All six pairs came from one room. **Zero of five touches** had two exchanges of actual warning. Two had sufficient predicted lead, the sole exit went unflagged and four additional static forecasts concerned drops without pairs. Median actual lead was 1.15 exchanges. The first rising mark alone still had two exchanges on three touches. A single mark plus an earlier motion estimate is a more useful next test than waiting for another frame. No motion changes, hardware result or safety inference.

Run `.venv/bin/python -m scripts.continual.early_arc`, then `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_early_arc.py`. Final scoring 1.134 CPU s internally, 2.306 s with startup. Five tests passed in 2.994 CPU s. The earlier screen used 1.814 s with startup and 2.641 s for tests. A follow-up reader attempt used 2.391 s before correcting the CL1419 summary key.
