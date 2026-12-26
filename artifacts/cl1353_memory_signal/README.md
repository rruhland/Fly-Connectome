# CL1353 · Does the actual height affect movement?

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/memory_signal.py) · [Data](results.json)

Reconstruct both preparation targets and memory choice at every [CL1351](../cl1351_action_evidence/README.md) release. Hold the earlier flights fixed. Each entry shows changed memory choices / changed joint targets among 28 subsequent decisions per panel.

| Replacement | Fixed grip | Changing arm | Short drops |
|---|---:|---:|---:|
| Rank by distance | 16 / 5 | 5 / 3 | 13 / 5 |
| Rank by visible arcs and distance | 13 / 3 | 4 / 2 | 5 / 1 |
| Retain full action for two visible arcs | 0 / 4 | 0 / 0 | 0 / 8 |
| Both visibility substitutions | 13 / 5 | 4 / 2 | 5 / 9 |

Height affected the target on 16 of 84 decisions compared with both visibility substitutions. Only six changed through ranking alone. Several different memories lead to the same bounded, rounded joint references. The short-drop motor responded to the measured magnitude more often through action retention. Neither the direction of the effect on play nor the consequences of sequential substitutions follow from this replay. Deprioritize further ranking tweaks.

Run `python -m scripts.continual.memory_signal`. CPU .92 s.
