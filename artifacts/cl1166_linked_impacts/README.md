# CL1166 · The first impact responds to a change intended for the second

[Protocol](PROTOCOL.md) · [Joint readout](../../scripts/continual/linked_impacts.cjs) · [Simulation](../../scripts/continual/linked_impacts.py) · [Checks](../../scripts/continual/linked_impacts_score.py) · [Results](results.json) · [Tests](../../tests/test_short_margin.py)

Preparing the lift can put downward velocity into the first contact. For a fixed normal, equal heights and restitution e, the contribution of both surface velocities to launch speed after two impacts scales with v₂ + e v₁. For each learned response filter add the corresponding earlier speed sensitivity and the earlier motion already underway to the direct joint calculation. Retain the second pitch target and the same bounded first increment. Recompute every exchange. Once the earlier estimate passes, use the original motor. The half-read adjustment in the [protocol](PROTOCOL.md) was informed by earlier timing observations. This comparison reuses those histories.

| Response updates | Speed model | Median first paddle speed, mm/s | Powered seconds | Pairs | Powered hits |
|---|---|---:|---:|---:|---:|
| Continued | [Ordinary](../cl1164_short_margin/README.md) | −18.50 | 12 | 2 | 14 |
| Continued | Linked | −4.84 | 12 | 2 | 14 |
| Frozen after setup | Ordinary | −18.43 | 13 | 1 | 14 |
| Frozen after setup | Linked | −6.24 | 12 | 1 | 13 |

Reconstructed each linked calculation from independent velocity matrices. The two response histories each had 53 linked readouts. The first command at a readout differed on 25 and 27 drops respectively relative to the matching ordinary history. Later offers can also differ because earlier commands have changed the history. The first impact never exceeded +50 mm/s. Downward motion remained on 26 of 32 first contacts for each linked player. None of the .50 cases earned a lift. Continued learning gained a pair on 116429 relative to the linked startup player, but the ordinary updating motor already earned that pair. Frozen linking lost 116406. No promotion.

All started 32 and kept four holds inactive. Median zero, best two, two preparation flags, peak 1.12 mm. Matched rapid turns for both updating players were 1.69/s and jerk per speed fell from 694 to 684. Compared with the linked startup player the linked updating one raised rapid turns from 1.30 to 1.45/s.

Run `python -m scripts.continual.native_batch linked_impacts 0 1 2 3` then `python -m scripts.continual.linked_impacts_score`. Generation 339.94 and verification 110.19 Python CPU seconds.
