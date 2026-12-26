# CL1174 · Which way will the joint move after a command?

[Protocol](PROTOCOL.md) · [Offline diagnostic](../../scripts/continual/signed_hold.py) · [Replay](../../scripts/continual/signed_hold_score.py) · [Results](results.json) · [Tests](../../tests/test_sustained_motion.py)

**A stationary target can hide continuing motion.** On previously examined [Desk 65 readings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) this model caught five of nine large excursions. [CL1156](../cl1156_hold_forecast/README.md) caught two, with far fewer false alarms and better peak error. Neither qualifies for release or stop decisions. This is an analysis of existing logs only.

Run `python -m scripts.continual.signed_hold` from a checkout with the recording in git history and NumPy installed. For a local log use `python -m scripts.continual.signed_hold path/to/readings.csv --history 10 --json`. History counts prior activations and defaults to zero for a file. Supply contiguous blocks by `id`, increasing `read_ms` inside each block, and six degree fields with `cmd_` and `enc_` preceding `shoulder_deg`, `elbow_deg` and `wrist_deg`. Each row's reading precedes that row's write. The ordinary report shows signed changes at the third read for the largest excursion in each activation. JSON includes all three forecasts and outcomes.

Learn signed displacement over one to three reads. Pool the axes with regularized individual coefficients. For training on moving commands, include command increments once their outcomes are observed. At prediction, assume zero future increments and exclude the pending write. An independent dense ridge fit reproduced the carried forecasts.

| Model | Mean absolute error across signed predictions ° | Peak error ° | Missed / 9 | False / 28 |
|---|---:|---:|---:|---:|
| Carried, updating | .110 | .137 | 4 | 9 |
| Carried, frozen | .112 | .139 | 4 | 11 |
| Updating from scratch | .110 | .123 | 5 | 8 |
| Shared coefficients only | .116 | .188 | 5 | 18 |
| Command history only | .093 | .118 | 7 | 1 |
| Assume still | .074 | .178 | 9 | 0 |

History 41–50, sequential evaluation 51–58. Same 37 overlapping holds as CL1156, median 99.98 ms. No qualifying hold in 55. Large means a measured excursion of at least three counts on any pitch joint. Third-read mean absolute errors were .186°, .105° and .137° with biases −.105°, +.021° and −.006° in shoulder, elbow, wrist order. Updating beat freezing even after dropping the strongest activation by each error difference. It failed the other comparisons. Rebuild with `python -m scripts.continual.signed_hold_score` in about .60 CPU seconds.
