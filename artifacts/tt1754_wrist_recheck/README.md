# TT1754 · First bounce with wrist images alone

**The combined change reduced first-rise error from 34.05 to 15.35 mm on the eight repeated releases.** All eight improved, by 0.76–46.43 mm. The goal was a 120 mm rise.

| Mean absolute error, wrist only | Profile A | Profile B | All |
|---|---:|---:|---:|
| TT1066 game estimate with original minimum speed | 33.68 | 34.42 | 34.05 |
| TT1711 displacement estimate with wider range | 12.20 | 18.51 | 15.35 |

This follow-up reused the [TT1750](../tt1750_changed_contact/README.md) releases after the hybrid result was known. The camera orientation and contact estimate still came from earlier two-camera table experience. During each drop the player received only wrist RGB, joint readings and references. It inferred the ball's distance from apparent size using a supplied radius. The contact and actuator changes were hidden from both players. No fit or parameter updates used the drop data.

The player commands were reconstructed from public packets. Native reissue verified all 16 first flights, clearance and actuator traces. The paired hybrid errors were 41.48 and 24.24 mm. This small historical comparison shows that the gain survived loss of the external view during these drops. It does not establish a general advantage for monocular tracking or test later flights.

[Plan](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1754_wrist_recheck.py) · [Reproduction](../tt1750_changed_contact/README.md)
