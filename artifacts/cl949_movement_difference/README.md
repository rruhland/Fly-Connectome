# CL949 · Ordinary play predicted the difference between two movements better than paired training

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/movement_difference.py) · [Results](results.json)

At the first readout, freeze the response estimate. Supply the two issued histories from CL948 and predict their difference over eight 30 Hz intervals. The two trajectories have an identical prefix. Later commands incorporate feedback, so this offline calculation cannot select a stroke at the first readout. Scores measure the difference between encoder changes projected vertically at the Ready pose. Flex, pitch and ball motion can make impact speed quite different.

| Prior | First drop | All ten | Four after mount change |
|---|---:|---:|---:|
| Assume zero difference | 15.6 | 21.8 | 20.5 |
| Generic | 23.3 | 27.0 | 27.3 |
| Six-second empty practice | 17.1 | 20.0 | 17.9 |
| Leveling only | 18.4 | 23.3 | 21.8 |
| Pooled earlier play | 18.4 | 19.0 | 16.3 |
| Recall earlier play | 18.4 | 18.1 | 12.8 |
| Recall earlier paired effects | 18.4 | 19.9 | 16.3 |

Values are mean absolute errors in mm/s. Ordinary play uses the earlier negative runs in order. Paired training gets both interventions but only the eight matched intervals from each. With uneven amounts of data, this compares the proposed training procedures. On all four activated returns to a previous delay, ordinary recall did better than leveling, pooling and practice. This exploratory result shares the earlier nuisance conditions. Two missed releases supplied no decision. Reject paired training here. Separate the contribution of familiar body dynamics from that of a particular source skill in CL950.

Run `python -m scripts.continual.movement_difference` with CL902 dependencies. Recorded Python CPU 0.31 s excluding Node.
