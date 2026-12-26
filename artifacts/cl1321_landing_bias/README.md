# CL1321 · Learn recurring drift separately from visual grip

[Protocol](PROTOCOL.md) · [Player and sessions](../../scripts/continual/landing_bias.py) · [Audit](../../scripts/continual/landing_bias_score.py) · [Data](results.json)

**A separate bias gained two powered hits over geometry alone and tied the existing CL1296 learner.** Keep CL1296. It had the lowest mean lateral speed after the first contact in all four rooms and the most third contacts.

Four fresh development rooms each have eight releases plus one held control. All vary the release, grip, setup and rebound. The first two keep the main simulated spin component negative throughout. The others reverse it for three offers starting at offer four and restore it. This tests whether past experience continues to help across changes. The cause of real sideways drift remains unidentified.

For the new learner estimate horizontal speed between the first two observed lows, divide by a nominal 3 m/s impulse and subtract measured pitch near the forecast first contact and visual grip angle. Add the running mean residual to the next visual estimate, including one zero prior and limiting the applied offset to three degrees. Grip geometry alone omits the residual. CL1296 instead learns from both complete and incomplete arcs and associates each flight lesson with wrist appearance. All three update their joint and optical response models.

| 32 releases | Geometry | Separate offset | CL1296 association |
|---|---:|---:|---:|
| Any second contact | 31 | 29 | 30 |
| Any third contact | 15 | 20 | 24 |
| Powered second contact | 21 | 21 | 22 |
| Consecutive powered pairs | 3 | 5 | 4 |
| Powered hits on the four first drops | 2 | 2 | 2 |
| On the four second drops | 4 | 5 | 5 |
| On all 32 releases | 24 | 26 | 26 |
| On 16 with persistent spin direction | 13 | 14 | 14 |
| On eight restored setups | 10 | 10 | 9 |
| Mean absolute outgoing lateral speed, mm/s | 175 | 149 | 115 |

No missed starts, false activations on holds or sustained warnings. All scored median one and best two powered hits. The separate offset retained every powered hit from geometry and added pairs on 132103 and 132120. Against CL1296 it lost a second hit on 132123 and gained a pair on 132125. Rapid arm reversals rose from 1.92 to 2.04/s vs geometry and 2.03 to 2.15/s vs CL1296. Respective median jerk per speed fell from 631 to 620 and 647 to 630/s².

The old association could learn after the ball left the edge on 132131. The new learner lacked a second visible low and carried the same 1.57° correction into the next two drops. Its next attempt ended after one contact while CL1296 reached six total contacts. Neither earned a powered return. See [CL1322](../cl1322_incomplete_flight/README.md) for the test removing only that teaching signal.

Run `python -m scripts.continual.native_batch landing_bias 0 1 2 3` then `python -m scripts.continual.landing_bias_score`. Simulation 520.74 CPU s, verification 146.72 CPU s.
