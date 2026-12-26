# CL1378 · No gain on constant restitution and more rapid reversals

[Protocol](PROTOCOL.md) · [Setup](../../scripts/continual/constant_check.py) · [Comparison](../../scripts/continual/constant_check_score.py) · [Results](results.json)

Run [CL1377](../cl1377_rebound_play/README.md) unchanged under the original [CL1368](../cl1368_surface_feedback/README.md) .54 and .61 drops. Each material now responds equally at all speeds. Four histories of eight offers plus one hold. Verify each history with regenerated feedback. Check the first drop of each setup against the earlier player through the first command difference.

| 32 offers each | Powered seconds | On .54 | Pairs | Consecutive powered hits summed | Missed starts |
|---|---|---|---|---|---|
| Carry | 17 | 3 | 1 | 18 | 1 |
| Neutral | 17 | 3 | 1 | 18 | 1 |
| CL1368 online | 19 | 5 | 0 | 19 | 1 |

Both new conditions lost the second on 133004 and 133021 and gained the third on 133031 vs CL1368. Identical wins between conditions. Two hits on the four first offers each. No powered triple, held start or sustained warning.

On 22.40 matched seconds carry increased rapid measured reversals from .357 to 1.518/s and median jerk per speed from 485 to 550/s² at similar speed (18.80 vs 18.89). Neutral also increased reversals (.313 to 1.746/s on 22.33 seconds). Preserve CL1368 as the smoother comparison. No claim about motion on hardware.

Run `python -m scripts.continual.native_batch constant_check 0 1 2 3`, repeat with 4–7, then `python -m scripts.continual.constant_check_score`. Use fresh audits after changing histories. CPU 443.13 seconds generation plus 129.53 verification excluding external processes.
