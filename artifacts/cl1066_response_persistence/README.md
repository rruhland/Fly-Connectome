# CL1066 · Learning from the arm during play raised the median from one to four

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/response_persistence.py) · [Audit](../../scripts/continual/response_persistence_score.py) · [Results](results.json) · [Tests](../../tests/test_intercept_body.py)

On the second half of CL624, all four CL909 players carried optical learning and began without a preparation movement or response library. The evaluator scaled pitch commands with three unfamiliar combinations in A B A C order, three starts per block. The learner received no switch signal. Only the nominal player omitted compensation. A new camera, sport, delay or contact law was not tested.

| Joint-response evidence | Total | Median | Zeros | Best | First start | Three changes | Eight repeats | Restored A¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal command | 17 | 1 | 1 | 3 | 3 | 4 | 10 | 2 |
| This game | 60 | 4 | 0 | 13 | 2 | 13 | 45 | 13 |
| This game and previous | 60 | 3.5 | 0 | 11 | 2 | 17 | 41 | 11 |
| Learn how often to trust previous | 50 | 2.5 | 0 | 18 | 2 | 24 | 24 | 6 |

¹ The restored A column overlaps the change and repeat columns. It covers games 7–9 on new launches. This does not establish retention of an earlier skill.

Within-game response learning gained 43 returns, 32 after removing the largest advantage. It improved both halves by 11 and 32 respectively. Reusing the previous game tied the total. Learning the prior odds lost ten against both competitors, 24 without its largest gain. The 18-return game came immediately after the change to C. No response memory improvement between games passed the screen.

## What the learner picked up

Keep two possible explanations for the current drive. Start with equal mass on a broad distribution and the previous game's joint likelihoods mixed with 10% broad mass. Score both against the new game's encoder history, assign fractional credit proportional to their evidence and use cumulative credit for the next prediction. There is no backpropagation. On the learned path the prior for persistence grew from .50 to .75 before the first change. It was .71 and .70 before the next changes. The method learned a base rate of recurrence. It did not anticipate when the arm would change.

Recomputing all three estimates under the same observed actions of the current-only player gave the following mean absolute errors for the first four moving writes. The gain labels are used only by the evaluator.

| Initial strength estimate | Repeats | Changes |
|---|---:|---:|
| Current only | .189 | .184 |
| Equal odds | .093 | .232 |
| Learned odds | .075 | .263 |

All four matched command histories showed both effects. Better initial prediction on repeats did not lead to better games. Later arrivals can diverge even when a local movement improvement is real.

## Motion and verification

All 48 games replayed to arm failure. All 187 returns received replies, 145 changed multiple dimensions. In row order, RMS command jerk per speed was 2126, 1893, 1884 and 1847 per second squared. Mean per-game observed RMS speeds were 2.05, 2.37, 2.32 and 2.39 rad/s with jerk per speed 1020, 1022, 1006 and 969 per second squared. Opening median jerk per speed increased from 492 nominal to 641 for current. No overall smoothness gain for the response learner. Optical writes were 29, 72, 72 and 62. This is a diagnostic with native simulation, altered response, assisted forecast, cue and recovery and 12 reused starts. No qualification or hardware evidence.

Run `python -m scripts.continual.response_persistence allocate` to reconstruct the subset. Run `python -m scripts.continual.native_batch response_persistence 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.response_persistence_score`. Recorded Python CPU 805.14 seconds.
