# CL1097 · An earlier change could save some edge losses

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/drift_reach.py) · [Results](results.json) · [Tests](../../tests/test_drift_reach.py)

Replayed all [CL1096](../cl1096_drifting_desk/README.md) continued-learning histories. The six missed starts remain misses. At each first authorized movement tested the 588 bounded three-joint pitch sequences of [CL1090](../cl1090_cycle_reach/README.md). The apparatus replay checked each original history and selected witnesses. As before, the initial contact earns no credit. A pair requires active second and third contacts, each with more than 50 mm/s paddle speed and at least 45 mm rise.

| Setup | Starts of 8 | Player active seconds | Reachable seconds | Reachable pairs | Pair and fourth touch |
|---|---:|---:|---:|---:|---:|
| Slow .64 | 8 | 7 | 8 | 0 | 0 |
| Mixed .59 | 8 | 7 | 8 | 0 | 0 |
| Fast .62 | 4 | 3 | 4 | 3 | 2 |
| Rigid .67 | 6 | 6 | 6 | 4 | 1 |

**Six of eleven edge losses had a pair available.** One of three weak seconds also had a pair. None of twelve low thirds did. The best single choice for each metric reached 25 seconds, three pairs or one pair with another touch. No active triple in 15,288 branches. The auxiliary touch count uses verified witnesses only.

These are hindsight choices across a restricted family after the existing preparation. They do not bound other actions, observation feedback, earlier movement or real hardware. The deployed player had zero pairs. Test if the player can use its own evidence to correct drift while preserving lift.

Run `python -m scripts.continual.drift_reach` in the CL1096 environment. 93.29 CPU seconds.
