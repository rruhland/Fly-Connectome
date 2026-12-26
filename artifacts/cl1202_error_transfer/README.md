# CL1202 · What prior movements help on the recorded arm?

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/error_transfer.py) · [Results](results.json) · [Independent implementation check](../cl1203_setup_review/README.md)

**Earlier movements of the same arm helped most.** Forecast each encoder change before reading it on archived Desk 65 activations 51–58. Start the same updating linear model from the simulated table prior at 51. Change only the initial library of movements. Use 198 examples per source, subsampling larger histories at even intervals. Match on four recent measured and commanded changes for each of three axes. Recompute the errors of the three nearest examples under the current eight-command response model and average with distance weights.

| Prior examples | Overall MAE ° | First five per activation ° | First activation ° | Turns caught / 6 | False calls |
|---|---:|---:|---:|---:|---:|
| None | .08001 | .06814 | .10654 | 1 | 3 |
| Simulated table | .07795 | .06843 | .09735 | 1 | 3 |
| Simulated bouncing | .07931 | .06992 | .10676 | 1 | 3 |
| Simulated motors following actual earlier commands | .08266 | .07285 | .10437 | 1 | 1 |
| Recorded movements 41–50 | .07211 | .05652 | .07045 | 2 | 1 |

Only the recorded source passed the early, overall, later and turn checks against fresh retrieval. The later advantage was .00166° after omitting the largest later gain. Freezing retrieval on the recorded library caught two turns without false calls, so the updating version failed the full comparison against frozen retrieval.

Carrying the linear fit from 41–50 as well yielded .07079° overall and .05643° early. Reusing the [original stored errors](../cl1196_motion_neighbors/README.md) gave .07180° and .06156°. A generic initial fit with equivalent practice gave .07138° and .05693°. All three caught two turns with one false call and missed all three abrupt turns on unchanged commands. This narrow historical sample offers little evidence of a table-specific advantage. Forecasts never drove the arm.

Run `python -m scripts.continual.error_transfer` after CL1199 with the published Git object `aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv` locally available. Python CPU 4.39 s.
