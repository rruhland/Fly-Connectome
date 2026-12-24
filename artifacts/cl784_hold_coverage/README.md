# CL784 · Every replay got the wrist displacement right and missed when it moved

[Protocol](PROTOCOL.md) · [Scoring and replay](../../scripts/continual/hold_coverage.cjs) · [Counts and individual events](results.json) · [Public readings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

**On attempt 58 the wrist moved zero counts, then −2. All ten simulations gave −1, then −1.** The two-interval displacement was exactly right. The recorded movement concentrated in the last 33.49 ms, from +433.11 to +466.60 ms. Both intervals used the retained profile, with no new write. The recovery change selected at +466.60 ms came after this encoder sample. Even allowing a neighboring interval within this hold, every replay stayed below the two-count threshold.

**Keep the stresses, but do not use agreement among replays to declare the arm settled.** This one quiet miss refutes complete coverage on the recorded holds. It was only one count beyond the maximum. Neither a three-count miss nor a second affected attempt met the stronger criterion for quiet misses. More informative for control is where the replays underestimated movement already underway.

## What the replays missed

Use the seven known [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) R8 activations other than 56, which supplied the disturbance. Of 168 completed intervals, 60 began with unchanged shoulder, elbow and wrist pitch targets. Across those 180 joint intervals, the measured change reached two counts 28 times (12 shoulder, seven elbow, nine wrist). One count is .08789°. We check each event against the most favorable replay, which may differ between events.

| Replays allowed on holds | All below threshold / 28 | None in correct direction / 28 | Observed magnitude above maximum / 28 | Any false alarm / 152 |
|---|---:|---:|---:|---:|
| Native, no disturbance | 5 | 6 | 15 | 12 |
| Native plus single and recurrent, both signs | 1 | 3 | 6 | 42 |
| All five in both response orders | 1 | 1 | 5 | 58 |

- **A missed reversal on 51.** From +233.43 to +300.10 ms, the shoulder moved −4, then +2 counts. No replay reproduced both signed events. The two matching the +2 also predicted +1 on the preceding interval. This was the only material reversal within these holds. Writes continued with all three logged targets unchanged. This earlier hold differs from the quiet terminal hold examined in [CL753](../cl753_repeat_settling/README.md).
- **Underestimated motion without writes.** On 55 at +166.88 ms the shoulder moved seven counts in magnitude vs at most four. On 57 at +99.72 ms the elbow moved nine vs at most six. Both exceed the maximum by .264°. Each was the only unchanged interval between target changes. In total 19/78 joint intervals with no write reached threshold. Four exceeded the largest simulated step.
- **Sparse late evidence.** All 28 events began within 100 ms of the read selecting the last pitch change. Five attempts supplied 75 later joint intervals with zero material observations and 12 alarms. Smaller movements can accumulate. This cannot establish a settling time. No material event in these seven attempts belonged to a pair of held intervals with net change ≤1 count. The failure on 58 concerns timing within a pair.
- **When pitch targets changed**, 128/324 joint intervals reached threshold. All ten models together missed six, including two large misses, and failed to cover the direction on eight including those six. They flagged 124 of 196 below-threshold intervals. Earlier actions can still dominate the next measured motion.

## Limits of the comparison

On 56 itself the shoulder moved −2 then +2 counts over +733.02 to +799.24 ms, invisible to a two-interval displacement score. One replay matched that reversal. The first interval after a pitch change is excluded from held motion here, so this is one scored reversal versus two under [CL738's](../cl738_real_envelope/README.md) broader terminal window. On R7, the ten activations used to estimate the response curves, all ten replays together missed four of 76 material held steps. A one-read allowance within the same hold covered all four in magnitude, although one direction remained uncovered across the 76. Neither group independently validates the simulator.

Reissue rounded pitch targets from rest using the normalized CL696 curves at 30 Hz and 7 + 25 ms delay, even for openings beyond simulated write limits. Use the native response and a shoulder/elbow exchange, each with zero, single ± and recurring ± disturbances. Round each simulated reading after adding the disturbance. Index comparisons by read, with recorded times for hold age. A changed target ends a hold after that row's sample. A false alarm means at least one replay crosses threshold while the observation does not. The direction test also requires crossing threshold. Reversals require two oppositely signed material increments in the same response within one hold, ignoring smaller steps.

The public angles are rounded. Timing varies, nearby samples are dependent, and pan and roll are unavailable. The recordings cover selected activations only. These results cannot separate timing errors, unobserved loading, encoder behavior or actual vibration between reads. They establish no mechanism, safe limit, blade behavior or physical readiness. No motor change or training. For future comparisons score consecutive signed increments from one response alongside path length and net motion, including during recovery.

## Reproduce

Run on table-tennis with the pinned public Git object. Generation used about 1.10 CPU seconds including Node startup and Git. Tests compare both nominal models to the independent CL738 convolution and all five native shoulder histories to CL753.

```sh
node scripts/continual/hold_coverage.cjs | diff - artifacts/cl784_hold_coverage/results.json
.venv/bin/python -m pytest -q tests/test_hold_coverage.py tests/test_real_envelope.py tests/test_repeat_settling.py
```
