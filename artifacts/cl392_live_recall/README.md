# CL392 · One calibration helped the next table games under hidden command changes

[Protocol](PROTOCOL.md) · [Live controller](../../scripts/continual/live_probe_recall.py) · [Verification](../../scripts/continual/live_probe_recall_score.py) · [Results](results.json)

The arm executes the CL389 calibration motion at the start of its first game. It observes the response through tick 32, then retrieves the observed difference from its four-tick prediction whenever a short probe resembles that original movement. Both arms receive the same ordinary CL390 practice, perform identical probes and play identical first games. Both first games end before a legal arm return. The control ignores prior observations on subsequent starts. Each synthetic interface is changed without notification. After starts 1–8, return to ordinary on 9–12, then reinstate the initial change on 13–16. No second full probe. No access to delivered motor commands or hidden state.

| Stage | Positive full / short only | Openings saved / lost | Negative full / short only | Openings saved / lost |
|---|---:|---:|---:|---:|
| Following first game, 2–8 | 4 / 1 | 2 / 0 | 6 / 2 | 3 / 0 |
| Ordinary, 9–12 | 5 / 5 | 0 / 0 | 5 / 4 | 0 / 0 |
| Changed again, 13–16 | 3 / 0 | 3 / 0 | 2 / 2 | 1 / 1 |
| All games including first | 12 / 6 | 5 / 0 | 13 / 8 | 4 / 1 |

**Passed the narrow pilot.** Both initial gains survive removing the most favorable paired game. The pooled recurrence advantage comes entirely from the positive panel. Nine opening wins gained and one lost give a net eight. Only three further returns separate the two players, and those opportunities can differ. One ineligible feed in each negative run restarted at zero. Opponent replies on all 25 remembered legal returns used first choice, with 19 multi-axis changes and four repeated changes.

The CL328 development roster and earlier motor were reused. The median rose from 0 to 1, immediate failures fell from 20 to 12, best two for both. This is a motor calibration test far from qualification. A single stored response is sufficient for this test. It cannot distinguish attention from simpler recognition or show ongoing learning from rewards. A deliberate sensing movement and consistent reset posture provide important assistance. This study does not test a new change mid-rally. The two interface changes and one opening were used in earlier diagnostics.

Reproduce with `python -m scripts.continual.native_batch live_probe_recall 0 1 2 3`, repeat with 4 5 6 7, then `python -m scripts.continual.live_probe_recall_score`. All 64 games passed independent native reconstruction and exact public reissue. 330.71 CPU seconds in 77.44 and 51.35 s elapsed. Remembered policy p99 1.07 ms, one late call of 6,249. Camera plus policy p99 47.15 ms with 978 late under concurrent rendering.
