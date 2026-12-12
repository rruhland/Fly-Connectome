# Learn the time left to finish a movement from a later sighting

At cue +6, predict how many control periods the ball has left to y = −1.53 m. The basic camera estimate assumes constant longitudinal velocity. Learn the difference between that estimate and a projection from the first later visible inbound packet at or past y = −1.30 m. This is consistency with a later observation. It does not require simulator contact time or the ball's spin.

Accumulate regularized least squares with an intercept, initial time estimate, longitudinal speed, their interaction and downward speed. Use one observation per award and four times the weight on mistakes. Clip predicted extra time to zero through three controls. If predicted arrival is at least 14 controls away at +6, recruit the TT766 movement. Otherwise use the original 20-control stroke. The learner never sees the later reading when choosing the movement. All updates follow the outcome.

Use TT754 closing first, then TT756. The first block uses the TT766 practice grade for changed actions. The later block has a matching live TT767 reissue for every selected change. This diagnostic holds future receipts and the optical lag measurement fixed even on changed actions. [TT775](../tt775_online_clock/README.md) tests actual complete play from scratch.

| Memory | TT756 activations | Rescues | Opening rescues | Mean timing error, controls | Slow subgroup error |
|---|---:|---:|---:|---:|---:|
| No learning | 7 | 3 | 1 | .363 | .815 |
| Reset each streak | 9 | 5 | 1 | .188 | .598 |
| Carry wins only | 13 | 7 | 2 | .116 | .369 |
| Carry faults only | 14 | 7 | 2 | .143 | .542 |
| Carry, uniform weight | 14 | 7 | 2 | .113 | .304 |
| Lock after TT754 | 14 | 7 | 2 | .116 | .301 |
| Carry with weighted faults | 15 | 8 | 2 | .114 | .274 |
| Hand trigger TT768 | 19 | 8 | 2 | .363 | .815 |

None lost a prior success on the later matched receipts. The weighted learner retained six modeled net gains on the first block at both endpoints. A one-shot advantage over several controls merits a live test. It is weak evidence for the specific weighting. The manual trigger matches the full eight rescues. Lag statistics on these panels informed the study.

[Protocol](protocol.json) · [Report](summary.json) · [Implementation](../../scripts/experimental/tt774_optical_lag.py). The comparison used 1.16 CPU seconds. Run `python -m scripts.experimental.tt774_optical_lag run`.
