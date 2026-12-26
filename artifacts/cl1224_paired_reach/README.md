# CL1224 · What can the same arm reach with different rebounds?

[Protocol](PROTOCOL.md) · [Paired physics replay](../../scripts/continual/paired_reach.py) · [Results](results.json) · [Motion family](../cl1090_cycle_reach/README.md)

**At .57 none of 588 diagnostic movements produced two consecutive powered returns on any of 31 starts. At .66 the same set contained a successful movement on 20 starts, and at .76 on 29.** These are hindsight counts in a simulated diagnostic. No player has been given these movements.

Each [CL1219 changing](../cl1219_response_return/README.md) history runs through its original first authorized joint readout. From the identical state, vary normal restitution and apply each bounded motion for up to one second. Joint travel, command rate and active thresholds stay unchanged. The movements synchronize pitch increments and hold pan and roll fixed. Some may reverse abruptly. The softer subset averages successive increments. The first touch contributes nothing.

| Restitution after cut | Possible powered second | Possible pair | Pair then fourth touch | Through fourth powered | Pair with softer change | Best single choice for pairs |
|---|---:|---:|---:|---:|---:|---:|
| .57 | 29 | 0 | 0 | 0 | 0 | 0 |
| .66 | 31 | 20 | 18 | 0 | 18 | 14 |
| .76 | 31 | 29 | 27 | 11 | 29 | 17 |

Each count is out of 32 offers with one denied start, maximizing each column separately. At the cut 121929 had already had its first impact. Omitting it gives 0, 19 and 28 possible pairs. Of the seven original weak powered seconds analyzed in [CL1222](../cl1222_joint_margin/README.md), six admitted pairs at each higher response. Of 20 starts admitting a pair at both higher responses, 12 had at least one common choice. A single choice worked at both on at most eight starts. These comparisons intersect the two lists at `choices[1]` by seed. They suggest that transfer requires recognizing when a previously useful motion will fail.

The archive reproduces the original encoder and contact sequences, then uses the [CL1090 actuator and collision evaluator](../../scripts/continual/cycle_reach.cjs) to test 54,684 alternatives. Four hundred branches including a witness for each reported per-offer possibility were checked with full command histories and original Python collision dynamics to 1e−8. Unchecked negatives, the limited family, the finite time window and the assumed model preclude any conclusion of physical impossibility. Real-ball response is unknown. [CL1225](../cl1225_passive_view/README.md) starts with a passive image measurement.

Run `python -m scripts.continual.paired_reach`. CPU 281.85 s including Node.
