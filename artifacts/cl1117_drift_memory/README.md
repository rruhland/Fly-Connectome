# CL1117 · A steering correction kept previous hits on four simulated setups

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/drift_memory.cjs) · [Simulation](../../scripts/continual/drift_memory.py) · [Checks](../../scripts/continual/drift_memory_score.py) · [Results](results.json)

The [CL1098](../cl1098_tilt_remainder/README.md) tilt correction reduced edge losses but displaced successful lifts. Estimate first-rebound drift from public observations, once per started offer. Apply the residual leveling correction on the next offer only when projected travel toward the tilted side exceeds one ball diameter over 250 ms. All players continue to learn body response and rebound strength.

| Across 32 offers | Active second | Consecutive active second and third | Three active hits |
|---|---:|---:|---:|
| CL1096 no residual leveling | 23 | 0 | 0 |
| CL1098 always level | 22 | 2 | 0 |
| Remember first velocity only | 23 | 1 | 0 |
| Continue updating velocity | 23 | 1 | 0 |

The single gained pair was 109635 on the rigid mount. No earlier second was displaced. Updating beyond the first estimate added no pairs. Matched later rapid turns rose from 2.95 to 3.11 per second and median measured jerk remained 693. Six missed starts, three recovery flags and four inactive holds per condition. The first four releases across installations had two active seconds in every condition. These are previously examined simulations. The opening contact receives no credit. Require upward speed above 50 mm/s and rise of at least 45 mm.

Keep the baseline. The velocity rule was informed by these histories and failed to generalize even across their four mounts. See [CL1118](../cl1118_return_spot/README.md) for a direct image measurement that is also available on the recorded arm.

Run `python -m scripts.continual.native_batch drift_memory 0 1 2 3` then `python -m scripts.continual.drift_memory_score`. Generation 320.58 CPU seconds, final audit 81.16. [Tests](../../tests/test_return_spot.py).
