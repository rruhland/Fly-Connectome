# Can a learned joint correction center the ball on the paddle?

A direct correction learned from earlier misses and successes raised the score on 59 later low shots from 25 to 28. It displaced five wins and reduced the number surviving both small height shifts from 19 to 17. On 14 low shots from the more varied opponent it remained at two. Keep the existing motor.

## Which contacts fail?

[TT2300](protocol.json) used the [TT2270](../tt2260_low_after_high/README.md) split. The public onset forecast must put the ball at or below 1.04 m at the receive line. All approaches predate the experiment. The earlier 99 were used for practice, the later 59 for transfer, and 14 from TT2260 for a second check. The groups contain different numbers of launches and shots from a launch can be correlated.

The teacher varied each of ten joint program coordinates by ±0.32 on the 99 earlier approaches, giving 1,980 additional native trials. The TT2160 measurement aligns ball and racket states before collision integration. Radius up to 76 mm with a front contact counts as face. The velocity of the moving paddle is measured at the projected material point. Misses use the closest recorded approach. [All unchanged outcomes](summary.json) matched TT2270.

| TT2051 | Face awards / touches | Rim awards / touches | Misses |
|---|---:|---:|---:|
| Earlier | 41/55 | 5/28 | 16 |
| Later | 21/29 | 4/19 | 11 |
| Rapid opponent | 2/2 | 0/8 | 4 |
| Additional earlier probes | 819/1,103 | 100/550 | 327 |

Across earlier centers and probes the median ball was 13 mm below paddle center on successful face contacts and 71 mm below on failed rim contacts. This is vertical separation in the world frame. It includes the influence of tilt. One-axis probes could rescue 16 of 53 earlier failures with hindsight.

## Fit and controls

[TT2301](../tt2301_learn_alignment/protocol.json) used the two signs for each action coordinate to measure how the movement changed lateral and vertical error, blade angle and normal speed. It solved one regularized least squares problem across all earlier approaches. On a failed return it aimed for a ball 19 mm below center, 6 mm lateral displacement in mirrored coordinates, the same tilt and 1.3 m/s normal speed. Paid returns were asked to keep their contact conditions and received higher weight. The wrist angle feature uses a fixed offset of 0.56 rad, distinct from the original TT2034 fitted wrist center. The deployed calculation would use the existing camera and body vector, predicted posture and timing, and projected height. It emits one joint program without backpropagation, a search or simulated contact information.

| Correction | Earlier 99 | Later 59 | Later saved / lost | TT2260 low 14 |
|---|---:|---:|---:|---:|
| Unchanged TT2051 | 46 | 25 | 0 / 0 | 2 |
| Aligned | 54 | 28 | 8 / 5 | 2 |
| Shuffled practice inputs | 44 | 26 | 3 / 2 | 2 |
| Constant input | 48 | 27 | 2 / 0 | 2 |
| Ignore earlier legal centers | 48 | 25 | 6 / 6 | 1 |

[TT2302](../tt2301_learn_alignment/summary.json) reconstructed the corrections and checked predictions a single approach at a time. The later face contacts increased by just one, below the target of three. The constant correction preserved all later wins. The full fit beat the controls in total and retained more earlier skill than the failures-only fit on the later group. The margin over the constant correction was one. Neither correction added an award against the rapid opponent.

With identical commands, both ±1 mm ball height shifts at public onset retained 32 → 39 earlier wins, 19 → 17 later and 0 → 0 on TT2260. This is a sensitivity diagnostic. The shifts include cases already past the bounce. No altered flight counts toward a streak.

See [TT2303–2315](../tt2310_rapid_practice/README.md) for a different test of how experience affects training speed.
