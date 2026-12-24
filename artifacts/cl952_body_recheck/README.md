# CL952 · Corrected motor training improved smoothness and still lost long runs

[Protocol](PROTOCOL.md) · [Reproduction](../../scripts/continual/body_recheck.py) · [Original evaluation](../../scripts/continual/body_diversity_score.py) · [Results](results.json) · [Tests](../../tests/test_table_receipts.py)

After [correcting the table clock](../cl951_table_receipts/README.md), the varied learner passed CL864's relative movement and settling checks. It gained one run through fourth over both frozen and narrow training. It lost nine active strikes against frozen. Removing its strongest gain left a deficit of 25. **Keep it experimental.**

| Body response | Second / pair / fourth | Active / 140–180 mm | Mean error ° | Jerk / speed | Reversals/s | Excursion ° |
|---|---:|---:|---:|---:|---:|---:|
| Varied, updating | 7 / 5 / 4 | 45 / 14 | .0609 | 677 | 15.00 | .005 |
| Varied, frozen | 6 / 5 / 3 | 54 / 38 | .1384 | 695 | 17.06 | .031 |
| Narrow, updating | 6 / 5 / 3 | 51 / 24 | .0868 | 659 | 18.24 | .028 |
| Narrow, frozen | 6 / 5 / 3 | 54 / 40 | .1344 | 722 | 18.98 | .054 |
| Generic, updating | 6 / 5 / 5 | 38 / 9 | .0548 | 652 | 14.55 | .081 |
| Varied, permuted | 7 / 5 / 4 | 43 / 14 | .0585 | 656 | 17.76 | .133 |

The generic control exactly reproduced the original scores. Compare prediction errors on the varied learner's identical public history, averaged per activated drop. Freezing applies only to the response model. Movement uses matched two-second windows and settling uses four common stops followed for 500 ms. The [earlier varied learner](../cl864_body_diversity/README.md) recorded 17.65 reversals/s and .080° median excursion on five common stops. The stop populations changed. Relative thresholds are neither a safety guarantee nor evidence of improved real-world movement.

The largest gain and both large losses came **after** successful early strikes. For 86402 the updating learner got 24 active vs 8 frozen. On 86406 and 86410 it got 5 and 9 vs 20 and 21. An extra fourth on 86409 was also obtained with permuted training. The varied online difference was +17 strikes on rigid and −26 on flexible blades. Room, camera and tool vary together. A matched tool intervention is needed before assigning causality. Compare the same public joint predictions against measured optical effects under a change of grip or compliance.

Replayed the six controllers across the same eight simulated releases and four holds apiece. All missed 86407. One run per player except narrow frozen remained open at eight seconds. Assistance includes simulated training actuators, optical initialization, a passive first impact and an existing bounce readout. This is a correction on known cases. No qualification or hardware action. Recorded Python CPU for generation and scoring 428.32 s excluding Node.

```sh
python -m scripts.continual.body_recheck train
python -m scripts.continual.native_batch body_recheck 0 1 2 3
python -m scripts.continual.body_recheck score
```
