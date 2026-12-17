# CL403 · Moving the stand did not resolve the common failures

[Plan](PROTOCOL.md) · [Native comparison](../../scripts/continual/height_recall.py) · [Score](../../scripts/continual/height_recall_score.py) · [Evidence](results.json)

Replay CL387 offers at a 50 mm lower simulated stand, matching arm-relative starts, incoming balls and original public cues. Change the forecast height used to recall five demonstrations. Full correction uses a supplied +50 mm, half uses +25 mm and reversed uses −50 mm. The original stands reproduce CL400 exactly. Minimum sampled shoulder gap at the lower stand was 10.79 mm. The two histories share launches.

| Legal / stable | Original | Lower | Full | Half | Reversed |
|---|---:|---:|---:|---:|---:|
| Robust openings | 23/22 | 17/13 | 22/19 | 19/17 | 10/4 |
| Robust later | 34/28 | 28/23 | 32/28 | 29/24 | 21/15 |
| Frozen openings | 22/19 | 17/14 | 22/20 | 21/19 | 9/5 |
| Frozen later | 24/22 | 19/17 | 22/18 | 24/21 | 13/8 |

On later robust offers full correction saved four and displaced six relative to original. On frozen it saved one and displaced three. Each lower-stand option made contact with only one of the four common low misses and returned none. Full correction recovers nine and eight legal over the uncorrected change across all opportunities. Both planned criteria failed. Keep the original stand. No online calibration was attempted. No hardware operation or physical recommendation.

Use CL161 settings with `python -m scripts.continual.native_batch height_recall 0 1 2 3`, then `python -m scripts.continual.height_recall_score`. 1,611 branches cost 81.67 worker CPU seconds in 35.27 seconds elapsed. [Tests](../../tests/test_height_recall.py)
