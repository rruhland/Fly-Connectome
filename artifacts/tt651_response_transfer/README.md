# Does the response generalize to other arm postures and arrivals?

**Stop this regression.** On 67 high-extrapolation TT571 arrivals, paired training made two gains and three losses. A constant correction won the comparison. Keep the evidence of local learning separate from transfer.

At the 59 practiced postures, linear interpolation between untrained direct commands scored 83/118 on the unseen half shifts versus 94 with endpoint practice. At the true center it scored 43/59 versus 47. The local gain survives the smoothing control.

To transfer, fit a kernel ridge correction to the direct joint rates from TT568 endpoint practice. The inputs are the public TT645 keys, including encoder and tracking history. Compare with the same regression using only center corrections, paired corrections shuffled across postures, a constant and simply averaging the prior at nearby sights. No practice on TT571. The 111 lower-extrapolation cases keep the original movement, so only the changed subset needs grading.

| TT571 model score | Legal / 67 | Gains | Losses |
|---|---:|---:|---:|
| Prior | 52 | 0 | 0 |
| Averaged prior | 51 | 2 | 3 |
| Constant correction | 54 | 3 | 1 |
| Center correction | 53 | 3 | 2 |
| Shuffled pairs | 51 | 3 | 4 |
| Paired practice | 51 | 2 | 3 |

The comparison changed both posture and ball path. It does not isolate which change prevented transfer. Training and checks took 13.1 CPU seconds. No native play or new qualification cases.

[Protocol](protocol.json) · [Results](summary.json) · [Transfer](../../scripts/experimental/tt651_response_transfer.py)

```bash
python -m scripts.experimental.tt651_response_transfer run
```
