# Transfer a finish while holding the incoming ball fixed

All eleven optical observations through cue +10 matched exactly across the two arm preparations on each of 59 arrivals. The median Euclidean distance between five joint angle vectors was 0.163 radians. Native replay of all 354 original endings matched every TT634 event digest. This allows a direct test of what posture changes do to the same movement.

| Finish moved to the other preparation | Legal out of 354 | Source successes retained out of 273 | New successes from 81 source faults | Arrivals solvable at both postures out of 59 |
|---|---:|---:|---:|---:|
| Original at its own posture | 273 | 273 | 0 | 51 |
| Same signed rates | 228 | 200 | 28 | 38 |
| Same absolute references | 264 | 227 | 37 | 44 |
| Same offsets from measured starting angles | 237 | 210 | 27 | 41 |

Absolute targets generalized best, but still lost 46 of 273 legal strokes. Of those losses, 32 came from moving a successful guided finish to the ordinary posture and 14 from the reverse. No representation met 95% retention. Even on an identical sight, net gains can obscure substantial turnover.

For the original row the table counts each success against itself. The raw report's own/kept field measures joint success of both independently acting original policies. An arrival counts as solvable at both postures if at least one of three finishes works at each. These are short training interventions from 24 selected games. No continuation, policy selection or qualification is implied. Reference rates and joint limits apply throughout. Native replay took 686 CPU seconds.

[Design](protocol.json) · [Results](summary.json) · [Reissue](../../scripts/experimental/tt652_same_ball.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt652_same_ball "$i" & done
wait
python -m scripts.experimental.tt652_report
```
