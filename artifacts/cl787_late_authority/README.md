# CL787 · Early recovery improved the terminal pose but lost a flexible sequence

[Protocol](PROTOCOL.md) · [Direct readout](../../scripts/continual/late_authority.cjs) · [Simulation](../../scripts/continual/late_authority.py) · [Audit](../../scripts/continual/late_authority_score.py) · [Data](results.json)

**Stop all four changes.** Local response estimates gained two active pairs without displacements. Through fourth, two starts improved and one was lost, for zero net after removing the best release. The flexible subset lost one net. Local beat table and coast by three through fourth each, but the simple cutoff came within one. No reliable behavioral gain vs unchanged.

| Mode | Pair / through fourth | Active | Open | Terminal near Ready | Full writes | Reversals/s | Jerk per speed s⁻² | Travel after expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL761 gradual | 11 / 7 | 37 | 0 | 2 | 433 | 17.10 | 690 | 1.58 |
| Local response | 13 / 8 | 43 | 1 | 6 | 306 | 18.80 | 746 | .88 |
| Table mean | 13 / 5 | 40 | 2 | 7 | 310 | 17.60 | 748 | .80 |
| One-read cutoff | 12 / 7 | 40 | 1 | 4 | 379 | 17.33 | 735 | 1.46 |
| Coast | 13 / 5 | 35 | 0 | 4 | 305 | 15.70 | 679 | 1.60 |

Use the 16 [CL775](../cl775_launch_energy/README.md) .70 original starts. For each joint compute predicted displacement by the optical deadline due to one maximum command of eight counts. Use its magnitude in counts, capped at one, as the fraction of the normal bounded pitch action to retain. Supply the remainder with the existing CL739 return toward Ready. Coast substitutes a zero increment instead. Local and coast use the joint response estimated in this drop, table uses the [CL770](../cl770_response_population/README.md) prior for this fraction alone. The simple comparison uses zero for the last exchange and one elsewhere. Every variant keeps within-drop adaptation in the original control. No cross-offer memory or teacher interventions.

All 16 starts per controller activated with no early writes, had active second hits and changed measured movement before hit three vs gradual. Local altered 169 decisions at median predicted lead 35 ms. Table, cutoff and coast altered 139, 76 and 148 at lead 29, 16 and 31 ms respectively. Local decreased second rise from 96 to 87 mm. None reached 140–180 mm. The measured speed fell from 15.67 to 13.62°/s with local. Reduced travel came with slower movement and more reversals per moving second. All motion checks passed within the registered 10% tolerance. Two seconds only, no waiting-only, retention or hardware trials.

Use CL775 environment. Generation and scoring about 218.21 Python CPU seconds excluding Node.

```sh
for i in 0 1 2 3
do
    python -m scripts.continual.late_authority "$i"
done
python -m scripts.continual.late_authority_score
python -m pytest -q tests/test_late_authority.py
```
