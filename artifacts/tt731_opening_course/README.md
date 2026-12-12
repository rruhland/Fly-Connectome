# Opening gains did not improve complete streaks

**Stop both the fixed opening change and the adaptive rule.** On 24 historical TT595 closing assignments, the ordinary drive earned a median of 8. A frozen delayed opening pulse earned 5. The learner carrying its own updates across all starts earned 4. Each variant of the pulse prevented one immediate failure in aggregate.

| Policy | Median | Total | Immediate failures | Best | Opponent answers |
|---|---:|---:|---:|---:|---:|
| Original TT553 | 2 | 100 | 8 | 22 | 100 |
| Ordinary TT708 drive | 8 | 221 | 4 | 33 | 220 |
| Frozen TT729 pulse | 5 | 215 | 3 | 38 | 213 |
| Reset each streak | 5 | 212 | 3 | 38 | 210 |
| Carried memory | 4 | 144 | 3 | 18 | 142 |

All initial receipts match. The carried learner rescued one opening compared with ordinary drive and lost none. It produced nine longer and twelve shorter streaks. The opening pulse changes the opponent's next physical return. Across all 142 follow-ups that the carried learner faced, it returned 122, compared with 200 of 220 for ordinary drive. The subsequent arrivals differ. These totals cannot tell us how the learner would have played the ordinary drive's later shots.

## What the learner did

The policy starts with TT729. At the first visual cue of each point it waits five ticks, six if the fifth estimate is descending or missing. A projection of the camera reading and actual joint tracking errors produces two continuous signed coefficients. These adjust the last few commands before the ordinary TT655 drive. Each new point starts with a new visual observer. The carried learner preserves the coefficient matrix and inverse covariance across all points and streaks. The reset variant keeps them through re-serves and starts again from the prior only on an actual arm failure.

On that delivery's public award, recursive least squares fits a target equal to the present output plus the chosen coefficients times 0.2 times the difference between reward and 0.8. This reinforces successes and weakens corrections after mistakes. Neither outcome establishes which direction would have worked better. Other deliveries use ordinary drive alone and give no opening credit. Carry updated from 22 wins and four misses. Its pulse differed from frozen on 25 of 26 decisions. Yet all 24 initial successes and failures were identical to frozen. The reset version differed from frozen only twice, on re-serves.

TT478 physically answered 142/144 carried returns (98.6%). The receive-line lateral range was −0.340 to +0.313 m, height 0.841 to 1.070 m, speed 2.78 to 4.81 m/s. Recorded offers were 83 lateral and 85 compact. This measures exposure on the roster. Full reachable coverage is unverified.

The audit reconstructed the memory timeline, 129 carried pulse commands and 2,393 drive or hold commands from the recorded inputs. All games end on an arm failure. The two opponent misses preserved the count without crediting a serve. A separate [native replay](witness-05.json.gz) of the carried 18 used 1,837 commands, verified all events and found no penetration in 14,690 samples including the terminal state. The closest pair was 15.3 mm apart. Native points for the four new streams cost 1,160 CPU seconds total, excluding initialization and the 24.5 CPU seconds for replay.

[Protocol](protocol.json) · [Results](summary.json) · [Player](../../scripts/experimental/tt731_opening_course.py) · [Audit](../../scripts/experimental/tt731_report.py)

```bash
for role in carry reset frozen drive; do python -m scripts.experimental.tt731_opening_course "$role" & done
wait
python -m scripts.experimental.tt731_report report
python -m scripts.experimental.tt731_report witness
```
