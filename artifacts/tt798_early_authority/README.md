# Starting the learned height correction four commands earlier

The older TT752 method estimates the effect of 10 joint drives on the face at contact. Here, extend that learned impulse response to 14 commands and measure the forecast at cue +6. Use the same signed height threshold of −55 mm. Compare the first four increments followed by normal TT788 control, their reverse, and the whole 14-command increment before recomputing the normal finish. The preview uses the original +10 warning to activate the early pulse in hindsight.

Of 2,571 ordinary strokes on the three historical combined rosters, the early warning flagged 173 and the original warning flagged 218, overlapping on 122. Rehearse all 269 flagged by either. Nominal grades for the original matched 249 physical awards. No new live games.

| Rehearsal | TT775 | TT783 | TT786 | Gains | Lost wins |
|---|---:|---:|---:|---:|---:|
| Unchanged | 77 | 87 | 63 | 0 | 0 |
| Early pulse | 74 | 77 | 53 | 6 | 29 |
| Reverse | 73 | 82 | 63 | 5 | 14 |
| Whole change | 71 | 82 | 63 | 12 | 23 |
| Preview | 72 | 74 | 49 | 7 | 39 |

**Stop.** Even access to the usual later alarm failed to make the early movement safe for successful returns. The preview alarm predicts a need for an intervention at +10 under the existing policy. It is a poor training label for this earlier one.

[Protocol](protocol.json) · [Scores](summary.json) · [Code](../../scripts/experimental/tt798_early_authority.py). Run `python -m scripts.experimental.tt798_early_authority run`. Preparation used 6.47 CPU seconds and grading 34.69. The first launch stopped before scoring because the earlier motor function required exactly ten controls. The new loop uses its same dynamics for all fourteen. Only the implementation hash changed in the registration.
