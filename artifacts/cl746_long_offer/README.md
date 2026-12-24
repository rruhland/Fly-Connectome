# CL746 · Score the whole flight and the motion after stopping

[Protocol](PROTOCOL.md) · [Extension](../../scripts/continual/long_offer.py) · [Audit](../../scripts/continual/long_offer_score.py) · [Results](results.json)

**The earlier horizon cut off meaningful strikes.** All 120 original trials reproduced their prefixes. Of them 44 still had a ball in play. Extending the horizon through four seconds added 50 active contacts across the five arms, including six whose rise was only partially observed. Every extended trajectory eventually lost the ball off the edge or settled. The counts through the fourth impact are unchanged.

| Motor | In play at old end | Added active | Total active | Runs ≥4 / ≥6 | Longest | Edge / settled | Near ready | Median travel after expiry, ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Early | 4 | 5 | 46 | 3 / 1 | 6 | 21 / 3 | 13 | .69 |
| Encoder | 10 | 9 | 55 | 7 / 2 | 7 | 7 / 17 | 10 | 1.21 |
| Online | 9 | 10 | 59 | 7 / 2 | 7 | 10 / 14 | 7 | 1.61 |
| Reset | 10 | 12 | 55 | 6 / 2 | 7 | 10 / 14 | 6 | 1.31 |
| Pooled then frozen | 11 | 14 | 63 | 8 / 1 | 8 | 9 / 15 | 7 | 1.51 |

All 24 offers per arm count. The longest run on each of the four coupled controllers was release 74520. Online had seven consecutive active contacts after the first passive impact, with rises of 142, 146, 142, 140, 143, 146 and 141 mm. Local face speeds ranged from 222 to 259 mm/s. Radius increased from 8 mm on the fifth contact to 72 mm on the eighth, near the 76 mm rim. This sequence used the flexible simulator and memory from one earlier drop. The encoder-only version tied its length. The pooled then frozen variant had **eight**. This is a single release and gives no evidence for a benefit from continual adaptation. The precise snapshot variant in [CL747](../cl747_snapshot/README.md) was scored over the original horizon only.

Median measured reversals for online were 23.5 vs 23 encoder and 15 early. Requested reversals were 31.5, 32.5 and 19.5 respectively. All writes stopped before the new horizon. Post-stop travel sums successive Euclidean joint changes in degrees after the permanent loss-of-permission read. Near ready requires every joint within .35° over the final five reads. A held offset can persist because no further writes are authorized. Changing the cutoff cannot establish a safe reset or an actual new release.

This experiment uses [CL745](../cl745_tool_control/README.md) for the launch states and prior memory at every start. Only continuations are stored. When permission had already expired, reissue the recorded prefix and propagate the stationary target. Otherwise regenerate the cameras from the beginning through permanent expiry. The remainder uses no new images. Neither the end state nor time remaining goes to the controller. History learned in an extension never affects another start. Keep a longer horizon in subsequent comparisons. These are simulated motions and estimated time windows, with no verification of live speed.

About 220.09 Python CPU seconds excluding Node. Run after CL745.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.long_offer "$k"
done
python -m scripts.continual.long_offer_score
python -m pytest -q tests/test_long_offer.py
```
