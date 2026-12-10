# TT523 · Does unseen spin explain short wider returns?

**Not enough evidence to prioritize spin at the current early action cue.** The latest native spin available before that cue modestly improved prediction of any legal return on one independent lateral panel. It did not improve detection of the specific short faults the controller needs to change. There were no lateral long faults in that panel, and almost no two-frame post-bounce observations could exist by the cue. No native simulator ran, and no privileged signal or model went into a policy.

The fit uses all 270 actual receives with early cues from 46 natural TT516 points, excluding generated families. One point had no feed, leaving 45 fitting origins. The evaluation uses 170 receives across the 24 independent TT519 incumbent streams. Each archived TT520 camera/body record matched a unique exact signed command and previous four-command mean in its precontact source interval. No receive disappeared from either roster. To obtain the diagnostic oracle, we use the most recent **already occurred** far-racket or table separation's recorded world spin. We do not borrow future table bounce, paddle contact or outgoing spin. This is an event-time sample, not exact spin at every control tick.

| 66 independent lateral receives | Public only | Public plus pre-cue spin |
|---|---:|---:|
| Short-fault ridge AUC, five actual shorts | .420 | .439 |
| Short faults found in top fifth, ridge | 1 | 1 |
| Short-fault 8-neighbor AUC | .433 | .439 |
| Short faults found in top fifth, 8-neighbor | 0 | 0 |
| Legal-return ridge AUC, 54 actual legal | .525 | .588 |
| Legal-return 8-neighbor AUC | .707 | .761 |

The whole-stream 95% resampling interval for the ridge short-fault AUC change was −.028 to +.074. For any legal return it was +.026 to +.097 on this particular held cohort, but release-held TT516 lateral legality ranking went the other way (.575→.550). Restricting the held sample to legal versus short and using the same ridge legal scores yields .444→.507. The lateral long direction is unidentifiable here. There were four lateral longs in training and zero in the separate evaluation. The unmodified eight-neighbor public model reproduces TT520's all-width short AUC .652 and Brier .0737. [All scores by release split and width](results.json) · [TT520 public baseline](../tt520_short_fault_risk/README.md)

## Could a bounce proxy arrive in time?

At the original action cue, lateral held spin was a median 271 ms old because only 32 of 66 receipts had already supplied a native table separation. Twenty-eight cues came before the table bounce itself. Even granting unobstructed 30 Hz stereo and an exact bounce timestamp, at most **8 of 66** lateral receipts had a chance for two post-bounce images by the decision, including **1 of 5** short faults. The subset with archived TT512 paired optical motion at these early cues contained 27 applicable packages and no short-fault examples, so an actual before/after velocity proxy cannot be graded on the short faults. This does not rule out changing the decision to a later cue or some other spin sensor. In a prior causal but tiny check, swapping spin just before two low faults and one paid hit changed none of their legal outcomes. [Actual earlier spin swaps](../tt303_impact_spin/README.md)

```sh
OPENBLAS_NUM_THREADS=1 python scripts/experimental/tt523_precontact_spin.py
```
