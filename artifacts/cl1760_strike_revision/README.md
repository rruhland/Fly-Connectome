# CL1760 · When should updated arm knowledge change a strike?

**Keep updating on each read.** Using the updated estimate only through the first optical revision preserved all 141 successful openings on the main comparison. It traded two nominal powers for two extra powers under timing shifts. With additional local memory it beat neither reference.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/strike_revision.py) · [Results](results.json.gz) · [Tests](../../tests/test_strike_revision.py) · [Hashes](files.sha256)

Take [CL1755](../cl1755_strike_lookup/README.md)'s 160 chronological attempts. 156 became active, 152 had a revised estimate of the next flight. The shoulder, elbow and wrist flexion each have an eight-tap model of command response. Reset uses CL1750's table estimate conditioned on the current preparation. Local adds the sequential correction from earlier observed openings. Each alternative learns from its own encoder increments, including when its input to the controller is held. Earlier preparation and optical observations come from the original recorded history. This isolates mechanical consequences. It cannot demonstrate successful adaptation over an altered stream of images.

The readout used to issue a joint rate can change on every read, stay fixed at entry, update through the revision then hold, wait until the revision to become active or update only at that revision. Waiting incorporates prior evidence. The calculation at the revision uses only the common history through that observation. Reissuing the original active and held actions matched [CL1756](../cl1756_strike_projection/README.md) at every pitch command and shifted grade.

| Reset readout | Reached one | Lost openings | Lifts 45 / 50 mm | Minima | Rapid pitch turns issued / measured |
|---|---:|---:|---:|---:|---:|
| Active | 141 | 0 | 198 / 181 | 171 / 166 | 96 / 87 |
| Held | 140 | 2 | 195 / 179 | 165 / 162 | 89 / 101 |
| Through revision | 141 | 0 | 196 / 179 | 173 / 168 | 97 / 89 |
| From revision | 141 | 1 | 197 / 181 | 165 / 165 | 91 / 93 |
| Only at revision | 141 | 1 | 196 / 180 | 167 / 163 | 87 / 95 |

Count consecutive lifts from physical contact two with paddle speed above 50 mm/s, required rise and contact before expiry. Minima sum the worst on each attempt across 13 offsets within ±10 ms. Pitch here measures three axes. The full arm in [CL1759](../cl1759_lift_archive/README.md) uses five. Peak observed pitch travel after expiry was 3.89° active and 3.95° through revision. The latter changed 119 movements, first differing a median three reads after revision. Waiting to use updates changed 131, first differing a median four reads before revision.

Local earned 194, 197, 193, 192 and 192 powers in the same order. Through revision reached 137 openings and 167 / 162 minima, both matching active. On first attempts reset through revision tied active at 47 / 44. No change on the strength of one timing score. 9.36 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.strike_revision
.venv/bin/python -m pytest -q tests/test_strike_revision.py
```
