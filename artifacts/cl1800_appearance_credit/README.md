# CL1800 · Recent drops were enough to recover the apparent restoration gains

[CL1799](../cl1799_camera_reuse/README.md) retrieved experience by the resting appearance of the ball. Keep exactly those four retrieval slots while selectively removing what they carry. All interventions use the same 48 genuine gaps, ordinary detections, displaced substitutes and unlaunched controls. False matches count substitutions on which the original detector was blank and a new mark would have been eligible. The original tracker can make its own separate errors.

| History available | Correct / 48 | False matches | Correct after restoration | Original six gains retained |
|---|---:|---:|---:|---:|
| None | 19 | 1 | 6 | 0 |
| Four nearest | 25 | 1 | 10 | 6 |
| Delete earlier area | 19 | 1 | 6 | 0 |
| Delete earlier brightness curve | 20 | 5 | 6 | 1 |
| Restart the four on known changes | 26 | 2 | 10 | 6 |
| Most recent four | 26 | 2 | 10 | 6 |
| Delete only first eight on restoration | 24 | 1 | 9 | 5 |
| Exclude the current block | 24 | 1 | 9 | 5 |
| Shift associations | 23 | 1 | 8 | 4 |
| Exclude matching camera family by evaluator label | 24 | 2 | 9 | 5 |

**Keep the area and exposure lessons together.** Earlier observations can replace missing evidence on the current fall. All six gains survive erasing the old bank at known changes. The nearest memories trade a true mark for one fewer false match compared with the most recent four. Removing only the first block loses one gamma recovery at 178424 while removing both preceding blocks restores it. Older knowledge can help or interfere depending on what other histories are present. A benefit from remembering a previous installation over learning again remains unproven. Four restored measurements from one setup cannot meet the two-setup criterion.

Repeat on independently varied camera geometries, illumination, actual occlusion and responses outside the fit grid. Include a restoration that occurs immediately before the first possible new lesson and compare with matched reset and recent history. The study is passive. No control changes. Final analysis 0.63 CPU s.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/appearance_credit.py) · [Tests](../../tests/test_appearance_credit.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.appearance_credit
.venv/bin/python -m pytest -q tests/test_appearance_credit.py
```
