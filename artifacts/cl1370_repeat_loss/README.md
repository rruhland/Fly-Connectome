# CL1370 · How well does a first rebound describe a later one?

[Protocol](PROTOCOL.md) · [Material experiment](../../scripts/continual/repeat_loss.py) · [Branches](branches.json) · [Measurement](../../scripts/continual/repeat_loss_score.py) · [Results](results.json)

**First and second apparent ratios on the eight Desk 65 activations were negatively correlated** (−.886). On 112 measurable drops of 128 from CL1368, CL1335, CL1336 and CL1296 the correlation was +.804. For these simulations the coefficient stays constant within each drop. Subtracting that coefficient leaves error correlation −.100. The recordings have only eight cases, a distinct opening movement and no known physical restitution. These results cannot distinguish a different material law from correlated errors.

Use the [first apparent response](../cl1326_apparent_bounce/README.md) at the nominal 40 ms lag. For the second, use [the relative image path](../cl1348_arc_crossing/README.md) and divide outgoing vertical speed relative to the face by closing speed. The intermediate flight contributes to both estimates. A longer interval can raise the first estimate and a larger estimated closing speed can lower the second.

| Second estimate lag | Median absolute gap, recorded | Gap >.10 | Median gap, simulated | Gap >.10 |
|---|---:|---:|---:|---:|
| 10 ms | .169 | 6/8 | .078 | 45/112 |
| 40 ms | .154 | 6/8 | .066 | 29/112 |
| 70 ms | .125 | 4/8 | .063 | 28/112 |

### Sensitivity of the physical search

Replay the [CL1369](../cl1369_release_runway/README.md) trajectories. Hold first contact identical for each command sequence. In later impacts vary the coefficient in both normal impulse and friction limit. Keep the original camera histories for the unedited player. Rerun the pitch search at authorized activation separately for each law. Robust pairs must survive ±60 mm/s changes of outgoing speed on second contact. All numbers use 16 offered drops per row, retaining one .61 missed activation.

| First → later | Original second hits / pairs | Pairs from original-law search | Pairs from matched search | Robust matched pairs |
|---|---:|---:|---:|---:|
| .54 → .44 | 0 / 0 | 0 | 0 | 0 |
| .54 → .54 | 5 / 0 | 0 | 0 | 0 |
| .54 → .64 | 12 / 0 | 0 | 0 | 0 |
| .61 → .51 | 10 / 0 | 0 | 0 | 0 |
| .61 → .61 | 14 / 0 | 1 | 1 | 1 |
| .61 → .71 | 14 / 1 | 5 | 13 | 11 |

The .61 → .71 condition has substantial unexploited opportunity, even though the first hit supplies no information to distinguish it from .61 → .51. It is a hypothetical stress case. Test whether learning the outcome across drops can guide subsequent movement. No live change or claim about hardware power.

Run `python -m scripts.continual.repeat_loss` then `python -m scripts.continual.repeat_loss_score`. CPU 16.43 plus 4.84 s.
