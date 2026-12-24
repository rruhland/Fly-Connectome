# CL912 · The first two readings revealed the drive setting

[Protocol](PROTOCOL.md) · [Model and analysis](../../scripts/continual/onset_model.py) · [Results](results.json) · [Tests](../../tests/test_travel_calibration.py)

**Recognition rose from 80 to 114 of 118 decisions.** The learner predicted what each simulated drive would do given the first joint command and compared the results with two actual displacements. The readout uses the closer prediction next time. Two readings span about 33 ms at the table controller rate. Fit one ridge model per setting on the same 34 earlier CL910 approaches with both banks, using the first control and its signed square. The settings are labeled during practice only. The held selector sees the issued action and measurements. Its response models stay frozen while its choice changes.

| Comparison | Correct drive after observation | Correct bank used | Legal | Stable |
|---|---:|---:|---:|---:|
| CL910 pooled deficit, carry | 80 | 78 | 75 | 65 |
| Broken command pairing, carry | 69 | 69 | 76 | 64 |
| Action model, carry | 114 | 107 | 80 | 69 |
| Action model, game reset | 114 | 98 | 81 | 69 |
| Supplied setting | — | 118 | 81 | 69 |

Rounding encoder readings to one simulated 12-bit count in both practice and evaluation preserved all four totals for the two action model rows. The broken count comparison achieved 69 correct diagnoses with carry. The experiment did not model camera timing, serial delays, variation in the initial pose or physical compliance. The noisy real arm may have much less information at 33 ms.

The carry selector chose the previous setting at all six changes and diagnosed the new setting correctly on each of those same attempts. It recovered 30 of 37 restored stock shots, tying reset. Better recognition did not beat reset on outcomes. [CL913](../cl913_onset_revision/README.md) tests using that evidence immediately. All evidence comes from the CL910 matched interventions, with no new streaks.

Run `python -m scripts.continual.onset_model`. CPU .16 seconds.
