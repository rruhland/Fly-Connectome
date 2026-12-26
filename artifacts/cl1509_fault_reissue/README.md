# CL1509 · What changed because of a single observation?

[Protocol](PROTOCOL.md) · [Native intervention](../../scripts/continual/fault_reissue.py) · [Audit](../../scripts/continual/fault_reissue_score.py) · [Tests](../../tests/test_fault_reissue.py) · [Results](results.json) · [Height check](../cl1511_fault_stability/README.md)

**One more opening after a loss and one more second shot after a win.** This compares using the preceding impulse with deleting it at the identical opportunity. A fixed halfway blend won more of these opportunities overall. Keep the causal test and reject the player.

## Give each lesson the same next ball

Take the twelve opening cues and all nine second cues from [CL1507](../cl1507_response_transfer/README.md)'s continuous player. Reconstruct its public state with the preceding observations, physical arm movements, actual receipts and learning. Check every recorded command and request. Freeze the history immediately before the affected cue. Restart the actual simulator from that point's launch, replay actions up to the cue and verify matching public camera and body readings through that decision. Use live optical observations, arm state, optical revisions and recovery from there until that shot resolves.

Carry uses the recorded update. Omit selects the motor fraction in memory just before incorporating the last observation. Latest selects the fraction implied by this observation in isolation. When unavailable, both retain the prior. Half sets the fraction to .5 irrespective of past impulses. This is an intervention on one action with unchanged optical gain. All branches use the same underlying player. Reuse identical fractions. Each later trial follows the recorded history even if a branch lost. The first ever cue supplies a reproduction control and all four choices won. The remaining cues include five after a loss with no readable impulse.

| Opportunities | Readings | Carry | Omit | Latest | Half |
|---|---:|---:|---:|---:|---:|
| Eleven new games after an arm fault | 6 | 8 | 7 | 8 | 10 |
| Nine second shots after a legal return | 9 | 5 | 4 | 4 | 4 |
| Total after any experience | 15 | 13 | 11 | 12 | 14 |
| Of those, intermediate racket only | 7 | 4 | 2 | 3 | 5 |

All 15 readable impulses changed the first applied action of the intervention compared with omission. Every changed result occurred on the intermediate racket. For each of these cases the blade contacted the ball in all arms.

| Launch and stroke | Ratio | Carry | Omit | Latest | Half |
|---|---:|---:|---:|---:|---:|
| 11812 first | Missing | .060 loss | .060 loss | .060 loss | .500 win |
| 3456 first | 1.651 | .426 win | .060 loss | .609 loss | .500 win |
| 13880 first | Missing | .397 loss | .397 loss | .397 loss | .500 win |
| 8806 first | 1.618 | .604 win | .397 loss | .708 win | .500 win |
| 15518 second | 1.714 | .374 win | .256 loss | .433 loss | .500 loss |
| 15766 first | 1.573 | .649 loss | .250 win | .849 win | .500 loss |

The numbers give the share of the weaker-racket motor. On 15518, mixing prior experience with the latest rebound saved the second shot against all controls. On 15766, the same rule spoiled the opening while both individual estimates gave legal shots. On 3456 and 8806, a previous failed shot changed which motion won at a different start. These cases demonstrate sensitivity to the observation and to previous memory. The arm never gets the hidden coefficient.

Use all five joints through the shortest recorded resolution on each set of branches. Measured turns per opportunity were 14.50 carry, 13.85 omit, 13.50 latest and 14.90 halfway. Corresponding jerk per speed was 1097, 1118, 1079 and 1107 in 1/s². Motor RMS speeds were 2.78, 2.77, 2.78 and 2.78 rad/s. These windows include recovery. The direct benefit over omission remained +1 without its best launch, tied latest after exclusion and lost to halfway even before exclusion. Motion also missed the criterion. No unselected starts, new streaks or physical trials.

[Cases 0](case-0.json) · [1](case-1.json) · [2](case-2.json) · [3](case-3.json). Recorded CPU 328.00 seconds excluding some subprocess costs. Regenerate in a disposable checkout with the completed CL1507 results, native environment and no CL1509 generated JSON.

```sh
python -m scripts.continual.native_batch fault_reissue 0 1 2 3
python -m scripts.continual.fault_reissue_score
python -m pytest -q tests/test_fault_reissue.py
```
