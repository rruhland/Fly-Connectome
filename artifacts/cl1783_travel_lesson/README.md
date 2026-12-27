# CL1783 · The useful direction changes from one drop to the next

**Reject the selection rule.** On 40 development attempts the learned choice lost two powers against ordinary motion and added eleven rapid measured turns. Every one of the 21 changes had negative mean value in practice. Choosing separately with knowledge of the outcome could gain nine powers and nine 45 mm rises on the 40 while preserving the motion criteria.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/travel_lesson.py) · [Results](results.json.gz) · [Tests](../../tests/test_travel_lesson.py) · [Hashes](files.sha256)

Use the seven quiet weak pairs from the first 36 [CL1780](../cl1780_flight_floor/README.md) searches that worked on all 13 timings. For each, regress the mean joint increment difference onto smooth windows aligned to the opening optical forecast. Retain half, full and 1.75 times this correction. These change the rate requested from the original bounded joint controller. Their effects depend on the actual arm response and later observations. Fit a single split on public observations to predict advantage over no change, charging for losses and fast turns. The data are faster arms from the same three earlier panels with both weak and lively releases.

The fitted rule applied direction five from 173713 only to arms in a narrow middle range of Ready response, 13 of 40. The constant rule chose no change. Reverse swapped choices on either side of the learned split while retaining the slow-arm exclusion. For hindsight use the best score across three timings on each offer, requiring no increase in rapid measured or issued turns and at most .2° more post-expiry travel. Rescore on all 13 timings.

| Player | Weak / lively powers | Minimum powers | 45 / 50 mm rises | Powered pairs | Measured / issued rapid turns |
|---|---|---:|---|---:|---|
| Ordinary | 20 / 29 | 46 | 61 / 58 | 14 | 23 / 20 |
| Split | 19 / 28 | 45 | 59 / 57 | 13 | 34 / 33 |
| Reversed | 20 / 30 | 45 | 62 / 58 | 14 | 34 / 30 |
| Ordinary frozen | 20 / 28 | 45 | 58 / 54 | 13 | 25 / 23 |
| Split frozen | 19 / 28 | 45 | 58 / 56 | 12 | 41 / 36 |
| Hindsight | 24 / 34 | 55 | 70 / 66 | 21 | 12 / 9 |

No new opening losses at nominal timing. The apparent hindsight median of two vs one elsewhere comes from choosing with future evidence under fixed camera observations. Direction 14 or 15 from 174919 accounted for three of four new weak pairs there. Test one of these directions with optical feedback from earlier drops in [CL1784](../cl1784_travel_play/README.md). Used 9.33 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.travel_lesson
.venv/bin/python -m pytest -q tests/test_travel_lesson.py
```
