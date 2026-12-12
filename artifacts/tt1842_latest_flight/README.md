# TT1842–43 · Does the player need to remember older flights?

**Keeping only the latest correction also reached the 4.5 s cutoff on every release.** Carrying earlier corrections forward improved centering in all four pairs. These short trials show no additional survival gain from that memory.

| Seed | Profile | Flights, latest only | Flights, 90% carry | Depth error, latest → carry |
|---|---|---|---|---|
| 1840121201 | D | 13 | 13 | 38.45 → 19.49 mm |
| 1840121202 | C | 13 | 14 | 12.03 → 11.58 mm |
| 1840121203 | D | 13 | 13 | 38.29 → 16.30 mm |
| 1840121204 | B | 13 | 13 | 14.76 → 8.42 mm |

This exploratory comparison reused the four new releases from [TT1840](../tt1840_optical_drift/README.md) after seeing initial results. It removes the contribution of the prior tilt at each update. The optical predictor, current error gain, saturation, body and cameras stay unchanged. Every player begins each bout with zero correction. The two feedback rules produce the same first update, and each pair's first action difference occurs only after a second update.

The descriptive mean absolute depth error fell from 25.88 to 13.95 mm, using impacts two through thirteen and weighting each release equally. We compare the signed offset of the ball from the paddle center along world y against the existing 16.34 mm usable-face target. This comparison includes later contacts than the frozen-player comparison because all eight runs completed thirteen flights. It does not test whether longer runs would separate the players.

[Plan](protocol.json) · [Runner](../../scripts/experimental/tt1842_latest_flight.py) · [Audit](../../scripts/experimental/tt1843_latest_audit.py) · [Results](summary.json) · [Tests](../../tests/test_tt1840_optical_drift.py) · [Reproduction](../tt1840_optical_drift/README.md#reproduction)
