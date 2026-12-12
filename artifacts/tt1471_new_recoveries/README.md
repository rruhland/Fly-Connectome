# Four recoveries verified with live vision

On the nine [TT1470](../tt1470_wing_contact/README.md) faults that neither late correction could save, [TT1453](../tt1453_motion_prior/README.md) found four solutions using earlier whole movements. All four earned a legal return on native replay. The training teacher selected the first successful variant on each same arrival. No deployed selector has demonstrated this result.

| Launch | Variant | Forward speed before → after, m/s | Face pitch before → after | Offset before → after, mm |
|---|---:|---:|---:|---:|
| 8862 | Mean | 0.86 → 2.49 | 39.8° → 37.7° | 70 → 40 |
| 2871 | 28 | 0.52 → 1.90 | 42.9° → 38.7° | 64 → 83 |
| 5979 | 35 | −3.97 → 2.23 | 33.4° → 38.1° | 94 → 65 |
| 15284 | 29 | 2.14 → 2.84 | 38.2° → 32.9° | 65 → 80 |

All four increased forward speed. Each originally interior contact also lowered pitch. The original rim glance on 5979 moved inward with higher pitch. Two solutions had projected offsets beyond the 76 mm face radius and may be fragile. The camera history and every action before onset were held fixed. The teacher supplied the variant index. Commands were regenerated from the observed onset, then stopped on visible outgoing motion. Reissue verified command and event digests through each award.

[Protocol](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1471_new_recoveries.py)
