# CL201 · How often does a nominal success survive a small shift?

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/repeat_contact.py) · [Analysis](../../scripts/continual/repeat_contact_score.py) · [Results](results.json)

All 146 nominal winning commands from the two separate CL200 panels reproduced their encounters, pre-impact data, exits and awards. Each was also scored from the original cut with ball height changed by ±1 mm. The ordered public commands were held fixed. Multiple commands share the same arrival. Repeats are dependent and do not include reacquisition of camera observations.

| Radius on original hit | A held / repeats | B held / repeats |
|---|---:|---:|
| Under 50 mm | 50 / 58 | 94 / 102 |
| 50 to under 70 mm | 28 / 34 | 40 / 54 |
| At least 70 mm | 14 / 22 | 11 / 22 |

Of 55 lost credits, 17 lacked a contact with measured separation, 17 involved the rim on one or both attempts and 21 were other measured contacts. The median time displacement on retained contacts was one native step, 2.08 ms. At the same estimated instant, extrapolating linearly over the difference, the incoming ball had moved 17.5 and 23.9 mm at median. That includes all intervening dynamics. It does not isolate the table bounce. With both impacts inside 70 mm, median changes in incoming velocity were .084 and .063 m/s and exit changes were .175 and .192 m/s.

**Finite blade geometry explained most of the large discrepancies.** For all paired wins and faults, use the normal from the nearest point on the solid disk to the incoming center, and the surface speed at that point. Relative to the flat-face model, RMS error of the velocity difference fell from 4.68 to 1.64 and 4.26 to 1.63 m/s. The squared reductions of 88% and 85% clear the gate. These results motivated [CL202](../cl202_center_memory/README.md). The control system never sees native contact geometry.

Recount with `PYTHONPATH=.:src .venv/bin/python -m scripts.continual.repeat_contact_score`. Regenerate the 438 branches using repeat_contact in the CL161 native environment. CPU 14.94 seconds excluding imports.
