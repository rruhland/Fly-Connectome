# CL902 · Practicing with an empty racket helped at the second contact, then gave up the gain

[Protocol](PROTOCOL.md) · [Learning and simulator](../../scripts/continual/ready_response.cjs) · [Trials](../../scripts/continual/ready_response.py) · [Replay](../../scripts/continual/ready_response_score.py) · [Results](results.json) · [Tests](../../tests/test_ready_response.py)

**Keep the existing online baseline.** On fresh simulated first drops, fitting the response of three pitch joints during calibration raised active second contacts from seven to nine. Both policies managed five pairs. The calibrated player lost one run through fourth. Freezing the fit after calibration reproduced the same pair and fourth outcomes as continued learning on every seed.

## What the learner saw

Each of four players first made [CL898](../cl898_active_ready/README.md)'s programmed six-second movement. All used the same broad visual readout, one second of preparation, the simulated [CL900](../cl900_support_relock/README.md) release check and direct joint controller. The warm player used the 180 command and encoder samples to learn a filter per joint via regularized linear regression. The inputs were the last eight changes in issued joint reference. Each target was the signed change between successive quantized encoder reads. Persist the fit and its accumulated evidence, clear the input history and continue updating during play. Cold uses only play to fit this response. Locked stops learning this response after the empty movement. Cross assigns each joint the next joint's calibration fit then continues updating locally. Other control components are shared. No memory carried from one drop to another.

Two of four rooms added one 30 Hz interval of lag to the three pitch response curves throughout calibration and play. Each lag appeared with both rigid and flexible tools. The actor observed the consequences through the encoders. No lag, grip or settling labels went to the fit. Each room offered three drops and a held descent. Grip angle, ball rebound and disturbance varied together within a room. The design cannot isolate their independent contributions.

| Body learning | Active second | Pair | Through fourth | Active / in band | Best run | Reversals / moving s | Jerk / speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calibrate and update | 9 | 5 | 3 | 21 / 3 | 5 | 15.44 | 723 |
| Cold updating | 7 | 5 | 4 | 23 / 3 | 6 | 15.17 | 752 |
| Calibration locked | 9 | 5 | 3 | 22 / 2 | 5 | 16.51 | 803 |
| Crossed, updating | 6 | 4 | 2 | 17 / 2 | 5 | 16.24 | 802 |

All medians were one active strike. Count upward speed above 50 mm/s and rise at least 45 mm after contact. The first hit was passive. A pair requires contacts two and three to be active, through fourth adds contact four. In band requires rise of 140–180 mm. These are two-second windows with unfinished flights. The four waits stayed at their prepared targets in every arm, no early writes occurred and all missed the same releases 90209 and 90211. This narrow check leaves hidden support unresolved.

Without extra lag the calibrated updating player made three pairs and one through fourth versus two and two cold. It gained a pair on 90210 and lost the fourth on 90202. With extra lag, two pairs and two through fourth versus three and two cold. It lost the pair on 90215. Playing from the correct fit helped against crossed memory but failed the cold and locked comparisons.

Recomputed calibration images, issued requests and contact histories. The independent batch reconstruction includes play movements before the first pitch readout. It verified all 1,257 recorded pitch fits, including 303 warm. Recorded Python CPU 316.96 s excluding Node and startup retries. No real movement or unassisted table-only transfer claim.

```sh
python -m scripts.continual.native_batch ready_response 0 1 2 3
python -m scripts.continual.ready_response_score
```
