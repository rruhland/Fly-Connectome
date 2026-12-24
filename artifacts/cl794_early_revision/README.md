# CL794 · Earlier evidence rescued two second strikes and no net fourth sequences

[Protocol](PROTOCOL.md) · [Direct actor](../../scripts/continual/early_revision.cjs) · [Simulation](../../scripts/continual/early_revision.py) · [Verification](../../scripts/continual/early_revision_score.py) · [Results](results.json)

**Stop the two variants.** Keep the [CL761](../cl761_common_lift/README.md) gradual joint control. Fresh replaces the opening prediction once from two rising intervals, with the original effort conversion and a correction bounded to two exchanges. Carry also retrieves [CL789](../cl789_repeated_ball/README.md)'s last observed correction until the new images arrive. Both wait for the same release evidence. No inferred event from this revision increments the observation count. Use four six-drop histories at .68, .77 and .86 from the first contact, with 12 changes, eight repeats and four starts. Passive first contact. Every release activated. Four held descents per controller had no permission, writes or memory change.

| Controller | Median absolute error, ms | Active 2 / 2+3 / 2–4 | Total active / in band | Zero active | Near Ready | Reversals/s | Jerk/speed s⁻² | Travel after expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 20.5 | 21 / 17 / 13 | 73 / 32 | 3 | 1 | 15.31 | 667 | 1.74 |
| Fresh | 11.4 | 23 / 18 / 13 | 77 / 32 | 1 | 0 | 16.11 | 645 | 1.89 |
| Carry | 10.7 | 23 / 18 / 13 | 78 / 35 | 1 | 1 | 15.53 | 653 | 1.48 |

The final provisional time is compared against each arm's own second contact. Both revised on 22 releases. Measured movement changed before second contact on 22 and 23, with median leads of 121 and 227 ms. Fresh gained a pair and preserved all existing wins through fourth. Carry gained a pair and traded one sequence through fourth for another. Carry lost one through fourth on switches and gained one on repeats. Only the extra optical memory crosses offers.

Use the CL789 environment and interpretation. Two seconds after release. An active hit requires upward speed above 50 mm/s and at least 45 mm rise. A pair requires hits two and three, through fourth requires two to four consecutively. The target band is 140–180 mm. The scorer checks the original fixed opening separately from the revision, recomputes its timestamp and replays the actual changing requests. About 284.73 Python CPU seconds excluding Node.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.early_revision
python -m scripts.continual.early_revision_score
python -m pytest -q tests/test_early_revision.py
```
