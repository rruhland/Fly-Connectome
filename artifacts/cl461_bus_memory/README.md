# CL461 · Many inverse updates and almost no changed motor writes

[Plan](PROTOCOL.md) · [Replay](../../scripts/continual/bus_memory.py) · [Tick lists](results.json)

Reissue CL460 online and an identical motor with learning disabled from the same observations until the first actuator difference. Finish the online replay and verify every command. The prior has 413,495 overlapping joint and horizon labels. New labels include the entire online run. Counts of differing actions and references stop at first divergence.

| Release | New labels | Changed internal actions | Different references at exchange | Largest difference in encoder counts | First different write |
|---|---:|---:|---:|---:|---|
| Center | 35,280 | 106 | 72 | 0.0363 | Tick 152 |
| Combined | 28,080 | 52 | 91 | 0.0196 | None |

Internal actions differed by tick 9 and references by tick 10 in both. With 4096 positions per turn the changes seldom crossed a rounding boundary. The combined run was identical through failure. A high update count says little about how much learning acts on the environment. [CL462](../cl462_local_inverse/README.md) changes confidence and checks actual behavior.

Run `python -m scripts.continual.bus_memory` on the archived histories. Primary, CPU time unmetered.
