# CL1754 · Neither new first-attempt opening survived all arrival times

**On both 175064 and 175136 the conditioned table response gained one nominal lift against the original. Its minimum was zero on each.** The extra opening in its minimum count came from protecting an existing lift on 175028. On changing grips three different camera corrections led to the same minimum scores.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/observer_margin.py) · [Results](results.json.gz) · [Tests](../../tests/test_observer_margin.py) · [Hashes](files.sha256)

Reissue all 184 movements from [CL1749](../cl1749_remount_response/README.md) and [CL1750](../cl1750_table_observer/README.md). Retain prehistory through the last passive sample. Reproduce every measured position and contact, then shift the ball through 13 offsets in ±10 ms while keeping commands and expiry unchanged. One minimum per offer, summed below. No additional independent evidence or adjusted camera feedback.

| Setup and response | Nominal 45 / 50 mm | Minima 45 / 50 mm | Minimum reach 1 / 2 at 45 mm |
|---|---:|---:|---:|
| Remount original | 31 / 31 | 26 / 26 | 18 / 7 |
| Remount drift | 29 / 28 | 23 / 22 | 17 / 6 |
| Remount absolute | 33 / 32 | 27 / 26 | 18 / 8 |
| Remount first evidence | 31 / 31 | 27 / 26 | 18 / 8 |
| Remount updating | 30 / 30 | 27 / 26 | 18 / 8 |
| First offer original | 17 / 17 | 14 / 14 | 10 / 4 |
| First offer cold | 16 / 15 | 15 / 14 | 11 / 4 |
| First offer table | 17 / 15 | 15 / 14 | 11 / 4 |
| First offer frozen | 16 / 14 | 14 / 14 | 11 / 3 |

Blade velocity was too low on four of the original five nominal opening failures on new arms and all three failures after table conditioning. One involved expiry. Several causes can coincide. No first opening was lost to the edge. After the last credited contact the original next landing was wide on seven of 16 new arms. Radius is diagnosed by extending the plane for the first missed landing only. No off-disk awards. Improving the opening requires upward speed at the right time. Longer sequences also require lateral control. Preserve existing permission and travel limits. Analysis used 94.72 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.observer_margin
.venv/bin/python -m pytest -q tests/test_observer_margin.py
```
