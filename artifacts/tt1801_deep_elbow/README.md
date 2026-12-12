# Deep shots with a steep exit respond to elbow timing

Nine distinct earned shots in the six archived practice sets bounced at least 1.10 m deep. All nine touched the learner's racket. Seven came from rapid panels and two from TT1391. The ordinary stroke earned one legal return on the rapid shots. All ordinary awards, precontact joint angles and departure velocities matched the originals within 1e-7 in [TT1800](../tt1800_deep_pulses/summary.json).

[TT1800](../tt1800_deep_pulses/protocol.json) tried 90 signed joint changes on every shot. Two of the six rapid faults became legal, each with a different positive elbow pulse. No other single joint rescued a fault. [TT1801](protocol.json) then tried 126 combinations of timing, elbow and shoulder on the same arrivals. Choosing an elbow pulse for each individual shot could rescue three faults. Adding shoulder changes did not expand that set. Neither TT1391 shot was recovered.

| Rapid launch | Prior forward, up (m/s) | One effective elbow-only pulse | Forward, up with option 47 (m/s) | Legal with 47 |
|---|---|---|---|---|
| 13341 | 1.17, 4.14 | +0.32 at lead 4 | 3.82, 2.39 | Yes |
| 15525 | 1.48, 4.36 | +0.48 at lead 5 | 1.49, 4.33 | No |
| 12547 | 0.98, 4.56 | +0.48 at lead 7 | 2.49, 4.32 | Yes |

All three recoveries were on balls that originally left steeply with little forward speed. The three other rapid faults had backward, downward or wide departures. The one original win stayed legal under every edit. Option 47 alone recovered two faults with a single shared setting. It added +0.24 elbow and −0.24 shoulder for four controls starting six controls before the TT1702 projected arrival, no earlier than control +6. With the same timing and elbow increment but zero shoulder, neither fault was recovered. For launch 9267 this edit turned a failed touch into a miss.

These are post hoc teacher outcomes. The depth filter uses actual bounces and the entries use archived optics with [TT1740](../tt1740_refresh/README.md) refreshed body feedback. The movement choices use the public onset packet. A player would need an independent optical trigger and live evaluation. No training shot here measures transfer.

[Results](summary.json) · [Paired outcomes](effects.npz) · [Runner](../../scripts/experimental/tt1801_deep_elbow.py)
