# Credit only the movement actually attempted

Use the 70 archived TT803 rehearsal comparisons. Each learner only observes its own chosen award after issuing the movement. Estimate legal probability separately for each movement with a symmetric beta prior and Gaussian weights on the anticipated radius, range and absolute width. Change when the estimated advantage exceeds .08. The fixed comparison, motivated by inspecting the rehearsal, activates for a predicted range under 2.35 m or projected width over 30 cm. All cases already exceed the 70 mm radial threshold.

| Pre-update selection after TT775 | TT783 and TT786 legal / 47 | Changes | Saved | Lost |
|---|---:|---:|---:|---:|
| TT788 | 21 | 0 | 0 | 0 |
| Always | 27 | 47 | 10 | 4 |
| Fixed comparison | 30 | 34 | 9 | 0 |
| Reset or successes only | 21 | 0 | 0 | 0 |
| Mistakes only | 27 | 17 | 6 | 0 |
| Locked | 21 | 2 | 0 | 0 |
| Carry | 21 | 1 | 0 | 0 |

**Reject this update.** After the first panel the carried learner almost never tried the new movement. The fixed comparison also had two losses on the first roster. Check it directly in native matched play with all three rosters. The rehearsal reanalysis took .04 CPU seconds.

[Protocol](protocol.json) · [Choices](summary.json) · [Code](../../scripts/experimental/tt804_attempt_memory.py). Run `python -m scripts.experimental.tt804_attempt_memory run`.
