# CL619 · Motor adaptation survives stronger and faster command changes

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/drive_retest.py) · [Verifier](../../scripts/continual/drive_retest_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drive_filter.py)

Reused [CL618](../cl618_drive_motion/README.md) without changing any parameters. CL586 provided the 188 decisions of two other 24-start rosters. The launches are disjoint from CL618 and the 15 calibration games. Both rosters have been used in earlier development work. Each of four streams switched approximately every three opportunities between ordinary gain, .69 and 1.31. Adjacent nominal blocks can merge at the end. The test introduced this synthetic interface after the common four initial commands on every attempt. The actual response is clipped to the native action bounds. No gain, switch or mapped reference reaches the adaptive policy. See [interface assumptions](../cl617_drive_filter/README.md).

| Legal returns | Original | Uncompensated | Carry | Reset | Simple | Informed |
|---|---:|---:|---:|---:|---:|---:|
| First roster / 122 | 98 | 76 | 97 | 99 | 97 | 97 |
| Second roster / 66 | 42 | 35 | 45 | 41 | 45 | 41 |
| All / 188 | 140 | 111 | 142 | 140 | 142 | 138 |
| Weaker / 57 | 43 | 26 | 43 | 42 | 43 | 41 |
| Stronger / 60 | 44 | 32 | 45 | 45 | 45 | 44 |
| Ordinary / 71 | 53 | 53 | 54 | 53 | 54 | 53 |
| First altered attempt after switch / 39 | 29 | 23 | 30 | 29 | 30 | 29 |
| Remaining altered / 78 | 58 | 35 | 58 | 58 | 58 | 56 |
| First return to ordinary / 20 | 12 | 12 | 13 | 12 | 13 | 12 |

**Rapid compensation replicated.** Against uncompensated, carry saved 34 and displaced three, including one displaced normal shot. Removing the strongest launch leaves +27. Altered shots alone gained 30. The original column has no perturbation. Against that reference the controller gained two with four saves and two losses. The two roster differences were −1 and +3. These are isolated attempts under an assisted base movement with archived prefixes. No streak improvement follows.

**Attribution.** Reset also infers the mapping throughout every swing. Carry won two more shots than reset overall but lost two on the first roster. Mean absolute gain error on the second command was .010 vs .310 reset on repeated changed shots and .456 vs .310 on the first changed shot. By command eight the aggregate changed errors were .022 and .048. Retaining an estimate provides an initial advantage that reverses immediately after switches. The simple bounded follower updates the same beliefs without a learned dynamics model. Its delivered commands differed from carry in 46 trials, yet legal outcomes matched on every trial. There is no demonstrated benefit from the extra dynamics fit or consistent score gain from carrying memory.

**Cost and checks.** Across 7,624 carry updates under load, median .884 ms, p99 7.70, maximum 162.66 and 30 over 16.67 ms. Across 7,619 simple updates the figures were .064 ms, 2.11, 100.97 and one over. These times cover only the adaptive command layer. No hardware claim. The native runner independently played the delivered rate tapes and checked contact, departure, landing and legal award. The verifier reproduced every decision from the actor's own public encoders, checked the changed schedule and audited restored original awards.

Under CL510 settings run `python -m scripts.continual.native_batch drive_retest 0 1 2 3` and `python -m scripts.continual.drive_retest_score`. Primary implemented and verified this study. Recorded CPU time 188.63 s.
