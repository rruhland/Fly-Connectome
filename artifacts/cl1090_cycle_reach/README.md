# CL1090 · Whole movements reveal more attainable consecutive hits

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/cycle_reach.py) · [Mechanical evaluator](../../scripts/continual/cycle_reach.cjs) · [Results](results.json)

**Eight of 26 starts had a two-hit witness.** [CL1089](../cl1089_third_space/README.md) changed the end of successful strikes and recovered only the existing pair. Here the movement can change from the first authorized command, including movements that affect the initial contact. The initial rebound contributes no points.

| Rebound | Authorized of 8 | Player active seconds | Reachable seconds | Player pairs | Reachable pairs | Pair plus fourth contact | Active triples |
|---|---:|---:|---:|---:|---:|---:|---:|
| .45 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| .53 | 8 | 0 | 1 | 0 | 0 | 0 | 0 |
| .61 | 6 | 4 | 4 | 0 | 2 | 1 | 0 |
| .69 | 7 | 7 | 7 | 1 | 6 | 5 | 2 |

Separate maxima by column. Across the same 32 [CL1086 early](../cl1086_early_request/README.md) histories, the best shared choice for active pairs succeeded on four, all .69. The strongest shared choice for active seconds scored twelve. Both are hindsight choices. None is deployed. On 108035 only one out of 588 movements made the pair. At .53 only 108025 had a successful second. These fragile cases motivate reporting the full distribution.

## Checks and limits

Use 588 unique pitch sequences, including softened reversals and constant pan and roll. One second of movement after the cue, stopping at five collisions or termination. Late rises can be truncated. Movement is bounded in local and absolute coordinates. The rolling optical policy is absent after this fork. The experiment probes what the mechanics allow.

All original joint measurements and contacts replayed exactly. Batch branches reuse a stationary actuator prefix after checking the original reference history. The ball, prior hits and oscillator state come from the original continuous replay. The JavaScript collision calculation applies tilt, flex, split steps and gravity. For 94 branches, including witnesses for every reported per-release possibility and three fixed indices per start, replay the full command history through the original actuator and the original Python world. Speed, rise, radius and time through the fourth collision agreed within 10⁻⁸. Unchecked negatives cannot exclude other movements.

Run `python -m scripts.continual.cycle_reach` in the CL1086 environment. 107.57 CPU seconds including Node for 15,288 diagnostic branches and replay.
