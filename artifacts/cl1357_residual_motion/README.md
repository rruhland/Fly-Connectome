# CL1357 · How much joint movement is already on the way?

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/residual_motion.py) · [Fit](fit.json) · [Evaluation](../../scripts/continual/residual_motion_score.py) · [Data](results.json)

Estimate the continuing effect of previously issued commands on the next encoder reading and the two readings after that. Update a single [response posterior](../cl1356_motor_evidence/README.md) from the table prior through the existing warm movement, preparation and completed play. At release use the most recent estimate from before that sample. Every step, take the last seven issued increments and compute two local and two shared predicted displacements. Learn a 40-weight correction to [CL1345](../cl1345_drop_practice/README.md) from those displacements and the public time estimate. The ordinary joint and rate limits remain. No trajectory search in the player.

Train with matched populations on the same 64 practice starts and perturbation distribution as CL1345. On 320 selection examples powered seconds / consecutive pairs went from 216 / 23 to 215 / 25. Compare on three previously seen panels with 32 opportunities each. Count five inactive trials in the denominator. Use the recorded revision, other axes and original expiry, holding the last pitch target after readout. Reproduce each initial trajectory's physical contacts and the CL1345 no-correction motor. Use the original CL1336 initial response on the changing-arm panel.

| Motor | Short hits | Long hits | Changing arm hits | Total hits / pairs | Weak hits | First hits |
|---|---:|---:|---:|---:|---:|---:|
| CL1335 fixed opening | 14 | 29 | 31 | 74 / 14 | 21 | 9 |
| CL1345 base | 15 | 28 | 30 | 73 / 12 | 23 | 8 |
| Continuous response | 18 | 28 | 30 | 76 / 12 | 25 | 8 |
| Warm estimate only | 18 | 28 | 30 | 76 / 12 | 24 | 8 |
| Frozen table estimate | 17 | 28 | 30 | 75 / 12 | 23 | 8 |
| Shoulder and elbow estimates exchanged | 16 | 28 | 30 | 74 / 12 | 23 | 8 |

Three gains without losses against CL1345. One gain and one displaced hit against the warm estimate. Continuous updates changed 85 of 91 activated command tapes yet tied the warm estimate on total power. No weak pairs or opening gains. See [CL1358](../cl1358_coast_play/README.md) for full feedback.

Run `python -m scripts.continual.residual_motion` and `python -m scripts.continual.residual_motion_score`. CPU 22.43 and 5.38 s excluding external processes.
