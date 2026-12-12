# Do acquired oblique movements transfer across parents?

**No improvement in legal count.** Learning from 189 successful TT680 targets produced at best the same 43/51 on the separate TT568 oblique approaches. No TT571 or live promotion.

| Direct skill | Legal | Gains | Losses | Predicted good setups |
|---|---:|---:|---:|---:|
| Prior | 43 | 0 | 0 | 21 |
| Append acquired movement | 42 | 3 | 4 | 25 |
| Predict acquired change | 43 | 3 | 3 | 22 |
| Shuffled changes | 41 | 2 | 4 | 20 |
| Append 137 actually paid pupil movements | 40 | 3 | 6 | 18 |

The two learners use the 960 earlier teacher drives. One adds the 189 acquired drives and refits the same local affine readout. The other learns the difference from its earlier command. Of 189 positive examples 178 changed the original movement. The selector uses the public camera threshold |vx| > 0.5 m/s at the decision clock and leaves the original drive untouched outside that region. The outcome data and actuator state after the decision are absent from the prediction. No game or parent overlaps the new practice. The evaluation remains an isolated training model check, with prior exposure to TT568 results in earlier experiments.

All five variants failed at 0, 89, 115 and 116, the four lateral cases among the five unresolved TT666 late searches. With hindsight the five variants collectively covered only 47/51. TT668 had physically returned three of those four with a different earlier movement and its associated chosen finish. This suggests testing how early the pupil can recognize such difficult approaches.

[Protocol](protocol.json) · [Results](practice.json) · [Implementation](../../scripts/experimental/tt681_oblique_transfer.py)

```bash
python -m scripts.experimental.tt681_oblique_transfer practice
```
