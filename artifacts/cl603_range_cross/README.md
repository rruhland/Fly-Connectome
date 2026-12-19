# CL603 · Test new camera combinations with delayed wrist detection

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/range_cross.py) · [Verifier](../../scripts/continual/range_cross_score.py) · [Evidence](results.json) · [Tests](../../tests/test_range_memory.py)

Each run starts with table experience only, or the indicated ablation. Gripper and external RGB cameras run at 30 Hz each. The registered camera poses, offsets, release and physics changed from CL602. Registration, starting posture, surveyed rotation, gravity, the initial near-rest assumption and the stronger post-approach steering design remain. The assistance control uses the older explicit target. The projection does not supply a bounce target.

| Flights | A | B | C | D | Total |
|---|---:|---:|---:|---:|---:|
| Original apparent size | 1 | 1 | 1 | 3 | 6 |
| Projected, updating | 7 | 9 | 16 | 1 | 33 |
| Projected, frozen joint inverse | 6 | 8 | 17 | 1 | 32 |
| Projected, empty joint inverse | 6 | 6 | 4 | 4 | 20 |
| Projected, assisted | 8 | 2 | 2 | 3 | 15 |
| Stationary | 2 | 2 | 2 | 2 | 8 |

Projection gained 14 and 13 flights on the respective rigs and retained a 12-flight gain after dropping the largest. It lost two flights on D. The motor failed to beat stationary on D, lost three there vs the empty joint inverse, and failed the frozen comparison on the second rig. No general online improvement. D stayed in play 3.50 seconds with nine credited flight events but indices jumped from 1 to 4. Only one qualified consecutively. The other updating durations were 3.12, 3.20 and 6.00 seconds, the last censored.

No early rejected intersections. All four runs lacked sufficient wrist detections until after the first decision. Encoder leads over the earliest paired impact were 35.4, 4.2, 39.6 and 4.2 ms vs aligned stationary. No expiry in these four simulations. [CL606](../cl606_late_range/README.md) challenges timing. Use [CL524 settings](../cl524_wrist_exchange/README.md).

Run `python -m scripts.continual.native_batch range_cross 0 1 2 3`, then `python -m scripts.continual.range_cross_score`. Primary implemented and verified this study. Reported CPU seconds were 518.66.
