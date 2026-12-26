# CL1227 · Rebound changes under shifted grips and releases

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/middle_play.py) · [Replay](../../scripts/continual/middle_play_score.py) · [Results](results.json)

**No consecutive powered second and third contacts on the 16 medium rebounds.** This is the set on which [CL1229](../cl1229_movement_field/README.md) tests transfer from separate bounce practice. Four new development installations use the [CL1219](../cl1219_response_return/README.md) simulation families, each with two drops, three with different rebound, three back at the original response, and one hold. Grip angle and lateral bias change a drop later each time. Simulated manual side-camera repositioning follows a picture recommendation. No hidden setup schedule goes into the player.

| Learning in play | Powered seconds / 32 | Consecutive second and third | Through fourth | All powered hits | Best run |
|---|---:|---:|---:|---:|---:|
| Startup joint calibration plus opening memory | 29 | 6 | 3 | 38 | 3 |
| Continuous joint updates only | 30 | 7 | 2 | 40 | 4 |
| Continuous joint updates plus opening memory | 29 | 8 | 2 | 40 | 4 |

One missed activation each. All medians one. All players powered all four cold second hits with a pair on one, and one pair on the twelve restoration offers. In the last row the learned opening changed six reads. It gained a pair and lost a powered second compared with joint updates alone. Continuing joint updates with opening memory gained two net hits over startup, distributed −2, +2, +2 and 0, losing pair 122734 and two triples. Matched rapid turns rose 2.52 to 2.98 per second, while jerk normalized by speed fell 727 to 691 per second squared. No promotion.

Run `python -m scripts.continual.native_batch middle_play 0 1 2 3` then `python -m scripts.continual.middle_play_score`. Python CPU 516.65 s generation and 145.58 s verification, excluding Node.
