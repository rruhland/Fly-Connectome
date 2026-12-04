# Physical returns under direct joint control

On 16 preassigned compact and lateral ordinary points, the current TT487 controller made **109 legal returns, all 109 physically answered**. Its longest two games reached 29 and 28. Its median was 3.5, with three playable opening faults. On start 10379, independent native replay of the signed commands reproduced all 29 earned arm returns and all 29 opponent answers in 46.55 seconds, with zero penetrations across 22,346 clearance checks including the final state. The earlier 24 full win-carry streaks remain the primary milestone sample (median four).

The challenger learned the change between the *commands the actuators could actually issue* for the teacher and the original motor policy at the same reference and observation. Both arms kept the same original controller, causal camera/body features, 60 neighbors, and local regression. Training retained the complete set of original lessons. Across 12 held-out teacher releases the new targets reduced release-wise active command RMS from .3888 to .3571 and near-contact RMS from .4217 to .4016. In autonomous play they cut returns from 109 to 38 and the median from 3.5 to one. Keep the current TT487 target correction. This is a direct test that improving teacher-action prediction can make full rallies worse.

| Complete points | Legal arm returns | Powered replies | Median | Best | Zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| TT487 current | 109 | 109 | 3.5 | 29 | 3 |
| TT494 issued-action labels | 38 | 38 | 1 | 10 | 5 |

[46-second film, same physical serve](29-answered-returns.mp4) · [Signed-command replay and clearance](native-10379.json) · [All paired results](transfer.json) · [Release-excluded command errors](grade.json) · [Protocol](protocol.json)

## Where rallies end for this checkpoint

The same frozen TT487 arm faced the qualified physical TT478 opponent on three disjoint assigned opening rosters. In TT487 there were 14 playable ordinary points and two absent feeds. TT489 had 24 full win-carry streaks. TT494 had 16 playable ordinary points. Across those 54 playable starts, the arm made 310 legal returns and the opponent answered all 310. Seven starts failed on the opening, but opening failures alone cannot explain the median. Of 47 starts that paid the first stroke, 23 reached five returns, nine reached ten, and three reached twenty. None reached thirty. These are descriptive counts across differently enrolled panels. The 24 TT489 full streaks remain the formal median sample.

| Complete playable starts reaching each length | Starts | ≥1 | ≥3 | ≥5 | ≥10 | ≥20 | ≥25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TT487 ordinary points | 14 | 14 | 12 | 6 | 3 | 0 | 0 |
| TT489 full streaks | 24 | 20 | 15 | 9 | 3 | 1 | 0 |
| TT494 ordinary points | 16 | 13 | 8 | 8 | 3 | 2 | 2 |
| All three | 54 | 47 | 35 | 23 | 9 | 3 | 2 |

[TT487 results](../tt487_teacher_residual/results.json) · [TT489 full streaks](../tt489_direct_streaks/results.json)

## Simulator correction

The initial evaluation constructed a second native world in the same Python process after grading. Teardown of the first world restored the stock arm posture while the policy expected the prepared posture. A cold reissue reproduced a previous 12-return reference point bit-for-bit and disagreed with the first evaluation. The invalid 0-versus-1 panel is retained under `invalid-double-world`. No checkpoint, scoring rule, inputs or assigned test starts were changed after the fault. Grading and physical play now start in different processes. Both before and after the corrected panel, the reference point reproduced the known 12 returns with identical commands, events and placements. The corrected games are reissues of the original assignment following this implementation fix.

```sh
python -m scripts.experimental.tt494_issued_correction
python -m scripts.experimental.tt494_native_witness 10379
```
