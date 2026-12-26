# CL1294 · Is a single lift reachable?

[Protocol](PROTOCOL.md) · [Simulator](../../scripts/continual/sliding_impact.py) · [Contact](../../scripts/continual/sliding_impact.inc) · [Tests](../../tests/test_sliding_drop.py) · [Results](results.json)

The offline search found a powered second contact on **16 of 32** CL1293 releases, compared with one from the original player. It found no consecutive powered returns. The unactivated release counts as zero throughout. The search uses privileged state and an archived stop position. Successful candidates establish feasibility in simulation. A failed finite search cannot establish impossibility.

| Movement | .46 ball | .56 ball | Same | 85% spin | No spin | Reverse spin | Exchange restitution |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| Preserve through first impact | 0 | 13 | 13 | 7 | 5 | 3 | 11 |
| Edit from activation | 2 | 14 | 16 | 10 | 4 | 4 | 10 |

The last four columns replay identical commands with one physics change, including possible new wins. No fresh camera observations. Average mean squared second differences across the whole tape were 5.59, 3.46 and 4.00 counts squared respectively. The movement constraints and optimization budget come from [CL1278](../cl1278_energy_paths/README.md). Preserve every unedited command before the allowed change and the reached endpoint at stop. The altered ball can also change which part of the paddle it hits.

The native simulator passed 93 branches and 278 contacts including two command changes per active start. Largest error among speed, rise, radius, time and vertical position was below 7e-14 in SI units against host replay. This is agreement between two simulation paths, with no physical calibration claim. Use for training only.

Run `python -m scripts.continual.sliding_impact` after [CL1293](../cl1293_sliding_drop/README.md). Recorded CPU 73.00 s.
