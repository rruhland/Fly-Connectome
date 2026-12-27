# CL1647 · When could the arm see the ball turn?

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/reversal_evidence.py) · [Scoring](../../scripts/continual/reversal_evidence_score.py) · [Evidence](results.json.gz) · [Audit](AUDIT.md) · [Tests](../../tests/test_reversal_evidence.py)

**A simple estimate of time to the paddle caught 96 of 98 upward steps. The updating wrist learner caught 87.** Timing limits the value of either signal. In [CL1642](../cl1642_flicker_play/README.md), where interruptions actually affected play, the motor was active on only one of the nine rising steps. Keep these estimates diagnostic. Preserve visual expiry, independent checks and the capped motor.

## What counts as a turn

[CL1644](../cl1644_wrist_precision/README.md) compared the ball to its last visible anchor. Here the observer predicts whether it rose by at least a quarter of its paused radius in the external image since the immediately preceding exposure. The grader can see the omitted centers. A step can be upward even while the ball remains below the visible anchor. This happened on 87 of 98 rises in the three edited release panels. The image measurement cannot establish contact, instantaneous velocity or a powered hit.

**Actual interruption.** The CL1642 capped player saw 12 interrupted drops. There were 24 assigned missing positions and 16 potential reappearances. Two current and two preceding centers were already missing, and five follow-ups fell beyond the recorded detections. Of the other 31 steps, nine rose on five drops. Flight time identified all nine with one false alarm. Updating and frozen each found eight with one false alarm.

- The only active rise was on 164212 at 300 ms. The wrist stamps were 234.9 and 298.9 ms. The most recent usable external velocity was stamped 187.9 ms. Both observers saw a rise, leaving **7.9 ms** before expiry. The arm stopped at the next read. A missing earlier center prevents confirming the immediately preceding descent.
- Five rises arrived on reads where play had stopped. The other three were on 164220, which never activated. Its first upward step was still 0.98 radii below the anchor. The ball was moving down in the wrist image and the learner voted 2/7 for a rise. Flight time correctly predicted that step.
- All three adjacent down-to-up transitions confirmed with the quarter-radius threshold in both directions occurred without an active motor choice. None of the 19 active steps supplied a new side velocity. Only eight of those steps preceded another usable velocity in the recording. None of these eight showed a rise.

## Fixed-history challenge

Practice used [CL1530 uniform-instant](../cl1530_stopping_play/README.md), excluding the tested setup index. The additional development panels used [CL1410 vision](../cl1410_free_drop/README.md), [CL1555 combined law](../cl1555_flight_switch/README.md) and [CL1637 warm](../cl1637_waiting_flight/README.md). All launch identities are disjoint across panels. These simulated rooms and players have been studied before. The masks leave earlier movement and later images as recorded. Estimates cannot show how changing the player would change the outcome.

From 80 drops, 246 of 266 affected steps had both grading centers, spanning 77 drops and 239 host reads. Ten current and ten preceding centers were unavailable. Seven graded steps lacked a fresh wrist pair and two had no eligible descent anchor. The 12 held descents supplied a separate 42 negative steps. Rows within drops overlap.

| Observer | Brier loss ↓ | Rises found / 98 | False / 148 | First offers loss | False on holds / 42 |
|---|---:|---:|---:|---:|---:|
| Continue practice with wrist | .06985 | 87 | 10 | .10444 | 9 |
| Frozen practice | .07292 | 85 | 11 | .10444 | 10 |
| Cold updating | .08571 | 84 | 14 | .05882 | 15 |
| Continue with phase alone | .05940 | 91 | 16 | .06663 | 13 |
| Wrist direction | .10569 | 83 | 11 | .14706 | 0 |
| Flight time alone | **.04065** | **96** | **8** | .05882 | 9 |
| Never rise | .39837 | 0 | 0 | .29412 | 0 |

Brier loss is mean squared probability error. First offers cover 34 steps including ten rises. Updating corrected three frozen decisions and displaced none, all changes on hidden steps. Compared with cold it gained 13 correct decisions and lost six. Compared with flight time it gained four and lost 15. The loss improvement over frozen was just 4.2%, short of the declared 10%. Omitting setup zero reversed the advantage (.07562 vs .07381). Removing the wrist reduced loss in every setup omission. Reject the learned combination.

| Release history | Graded steps | Rises | Updating loss | Frozen loss | Flight time loss |
|---|---:|---:|---:|---:|---:|
| CL1410 | 96 | 42 | .09885 | .09418 | .04167 |
| CL1555 | 74 | 26 | .03999 | .03971 | .04054 |
| CL1637 | 76 | 30 | .06230 | .07841 | .03947 |
| All concealed centers | 146 | 40 | .07534 | .08093 | .04795 |
| All first returned centers | 100 | 58 | .06184 | .06122 | .03000 |

## What information was useful

At each actual host read, forecast the full batch before using any of its external centers. Start at the last earlier observed descent of at least half a radius, no more than 160 ms old. Estimate time until the ball center is one radius above the observed paddle face. Use observed vertical speed corrected to the end of the interval, gravity and a 20 mm radius. The simple rule predicts rise when the queried interval midpoint passes that estimated arrival. It assumes a continuing fall and ignores paddle motion. Eight false alarms on drops were all within 10.7 ms of the estimated crossing. Both missed rises lacked anchors. On held descents, which stop in midair, the rule produced nine false alarms across eight offers. Wrist direction alone produced none. Do not use flight time as release evidence.

The learner compares the time relative to estimated arrival, vertical wrist speed and the difference between wrist and external interval midpoints. Each of the seven closest earlier offers casts one vote from its nearest example. Use all available offers when fewer, and flight time when empty. Every observed adjacent pair can teach several configurations of earlier anchors, but each prior offer has one vote at most. Keep measured lessons for the next offer only after the current offer ends. Frozen keeps the same initial bank. Cold starts with no bank. Use phase alone when wrist evidence is unavailable. All methods presume a recent visible descent, otherwise they report no rise.

**Timing audit added after the primary comparison.** Of the 98 rises, 46 followed a measured descent of at least a quarter radius, 45 followed a smaller or non-descending step and seven lacked the extra center. Flight time found all 46 adjacent turns, updating 37. Across all 98, 71 arrived more than 120 ms after the last usable velocity preceding the mask. Within that clock, flight time caught 27/27 with four false, updating 18/27 with five false. Only five rises had a full further 33⅓ ms available without a new velocity. This is an upper bound on opportunities. Actual authorization and the counterfactual movement are unknown on edited histories.

If tested further, check time to the face **before** the gap on new supported descents and moving paddles. Quantify opportunities for an earlier bounded action while still preserving the stop. A late estimate of the turn cannot recover an expired observation.

## Verification

The [first pass](initial.json.gz) shortened calibration on ten offers where the last pause frame and next exposure shared a read. The [correction](AUDIT.md) uses all twelve after that read. Only two binary decisions changed, both in the learned phase-only comparison. Initial source hashes describe the earlier pass. The current scorer verifies the corrected evidence, including the protocol, audit, implementation and input hashes. Both passes used 3.81 CPU seconds together (1.77 + 2.04). Eight tests passed separately. No backpropagation, hardware or deployment changes.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.reversal_evidence_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_reversal_evidence.py
sha256sum --check artifacts/cl1647_reversal_evidence/files.sha256
```

[Initial observer](initial_source/reversal_evidence.py) and [initial scorer](initial_source/reversal_evidence_score.py) preserve the exact files corresponding to the two earlier implementation hashes. The [initial replay test](../../tests/test_reversal_evidence_initial.py) reconstructs the original paths in a temporary copy and verifies the complete earlier result without changing the current observer.
