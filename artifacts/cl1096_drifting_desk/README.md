# CL1096 · Rebound memory gained seven strikes, with no consecutive hits

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/drifting_desk.py) · [Replay](../../scripts/continual/drifting_desk_score.py) · [Results](results.json)

Four fresh fixed camera and arm arrangements, 32 releases and four holds per player. Reuse [CL1094](../cl1094_one_setup/README.md) unchanged with a new distribution of starting conditions. Increase release height by 40 mm, add −65 mm/s along the paddle to drop scatter and use 4.5–6° positive mounts. These choices probe possible sources of [CL1095](../cl1095_activation_view/README.md) optical discrepancies. The physical parameters of the real setup remain unknown.

## Learning

| Metric | Continued rebound learning | Fixed .8 |
|---|---:|---:|
| Active second contacts | 23 | 16 |
| Consecutive active pairs | 0 | 0 |
| First offers, active hits | 2 | 2 |
| Later second arrival error | 23.25 ms | 47.95 ms |
| Rapid measured turns per second | 2.81 | 2.97 |
| Matched measured jerk | 693 | 853 |

The learner gained four hits on slow .64 and three on mixed .59, with no lost hits. Fast .62 and rigid .67 tied. All learned gains occurred after the first drop, with identical release misses (six), preparation flags (three) and no held starts. Both players update body and camera knowledge. The difference isolates memory of previous optical rebounds in this simulation.

**Two distinct failures prevented a pair.** After the 23 successful second strikes, eleven left the edge before the third and twelve made another contact but rose less than 28 mm, below the required 45 mm. The latter occurred on slow and mixed. No carry advantage in sustained play. [Tests](../../tests/test_drifting_desk.py) recheck the split.

## How well did it resemble the desk?

| Median | Recorded Desk 65 | CL1086 early | CL1096 carry |
|---|---:|---:|---:|
| Activation gap in held radii | 9.85 | 7.70 | 9.50 |
| First low in ms | 114 | 80 | 105 |
| Approach offset change in radii | −.55 | .55 | .37 |
| Between-low drift in radii | 2.41 | .91 | 1.51 |
| Interval in ms | 224 | 224 | 272 |
| Rise in radii | 2.19 | 2.22 | 3.45 |

The old three-feature test matched four of eight activations on both CL1086 and CL1096. Requiring all six features simultaneously within 32 ms or one radius increased coverage from one to two (54 with 109629, 58 with 109608). CL1094 matched none. The new test passed its limited improvement criterion. Approach direction still differs, interval and rise worsened, and six recorded activations have no joint match. Real recordings were selected by activation and used a different player. Hardware readiness remains unverified.

Run `python -m scripts.continual.native_batch drifting_desk 0 1 2 3` and `python -m scripts.continual.drifting_desk_score`. Generation 259.43 CPU seconds and analysis 78.47.
