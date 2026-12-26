# CL1350 · Remember effective preparations

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/hold_success.py) · [Replay](../../scripts/continual/hold_success_score.py) · [Results](results.json)

The [observer](../cl1349_bounce_value/README.md) estimates both rises from the last flight. Use their clipped fractions of 45 mm and 20 mm multiplied together as the weight of the pitch that actually produced the flight. Keep the existing correction for the remaining weight, including the entire correction when either arc is missing. The wrist camera retrieves the nearest compatible lesson as before.

Each cell reports powered hits and consecutive powered pairs over 32 simulated drops. The initial landing earns no credit. Each panel includes four rooms with eight releases each and four additional held controls. Vision removes previous flight lessons for pitch preparation only. Motor and optical adaptation continue. Trials are paired development histories with identical first traces in all four rooms.

| Panel | Vision | Earlier correction | Retain action |
|---|---:|---:|---:|
| [Fixed grip and variable release](../cl1346_weak_opening/README.md) | 30 / 2 | 23 / 0 | 27 / 2 |
| [Changing arm and grip](../cl1336_changing_arm/README.md) | 27 / 5 | 31 / 9 | 31 / 8 |
| [Short drops and changing grip](../cl1339_short_follow/README.md) | 19 / 0 | 19 / 1 | 19 / 1 |

Fixed grip gained two second hits and both pairs without displacing a powered second. Gains came in two rooms. Mean absolute lateral velocity increased from .148 to .171 m/s. The arm exchange gained a powered second but displaced a pair. Hits after restoration fell from 12 to 11, compared with eight from vision. The short panel retained the same powered shots. No triples or new missed activations. All first drops matched the earlier results, four, four and two powered hits respectively. Fast direction changes per second on matched windows compared with the earlier correction were 1.85 vs 1.85, .91 vs .95 and 1.19 vs 1.32. No new flags. Keep experimental.

Generate with `python -m scripts.continual.native_batch hold_success 0 1 2 3` and repeat with 4–7 and 8–11. Run `python -m scripts.continual.hold_success_score` for audits and comparisons. Append a panel name (`new`, `long` or `short`) to regenerate that audit separately. CPU 578.61 s generation and 249.86 s replay and comparison.
