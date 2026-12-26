# CL1365 · A shared motor remains competitive under shoulder uncertainty

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/travel_practice.py) · [Fit](fit.json) · [Scoring](../../scripts/continual/travel_practice_score.py) · [Results](results.json)

Use the same 64 practice starts, random draws, initialization and 320 selection cases as CL1345. Normal practice reproduced the previous weights exactly. Change the internal shoulder reference after motor output, keeping public commands and bounds intact. Compare the two extremes, alternating extremes during practice and the CL1361 motor after removing its projection. Each cell gives summed consecutive powered hits after the first impact and number of pairs. A powered hit requires rising paddle speed over .05 m/s and at least 45 mm ball rise. Only 91 of 96 development drops activated.

| Simulated shoulder | Normal practice | Limited practice | Mixed | CL1361 unprojected |
|---|---:|---:|---:|---:|
| Normal | 73 / 12 | 74 / 14 | 76 / 14 | 77 / 14 |
| Limited | 70 / 10 | 72 / 14 | 72 / 13 | 73 / 12 |
| Halfway | 75 / 12 | 73 / 14 | 73 / 14 | 73 / 12 |
| Limited only on increases | 74 / 12 | 75 / 14 | 76 / 14 | 77 / 14 |

The normal specialist lost on its own plant. Limited practice retained pairs well, but identifying the shoulder from [movement](../cl1364_travel_memory/README.md) gives no clear reason to switch. On the normal plant, first-offer totals were 8, 9, 9, 9 and totals below .60 rebound were 23, 20, 22, 22. Fixed histories from CL1330, CL1296 and CL1336 retain their body estimates, other axes and first camera revision. No physical or full feedback result.

Run `python -m scripts.continual.travel_practice` then `python -m scripts.continual.travel_practice_score`. 53.14 CPU seconds.
