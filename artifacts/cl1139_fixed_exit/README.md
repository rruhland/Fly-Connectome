# CL1139 · Better velocity feedback recovered one hit but missed the baseline

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/fixed_exit.py) · [Replay](../../scripts/continual/fixed_exit_score.py) · [Results](results.json)

Use [CL1138](../cl1138_exit_frame/README.md) to estimate ball velocity in a stationary external camera. Only the public detection history enters this update. Keep the pitch correction rule, direct readout, calibration, body learning and holds identical to [CL1136](../cl1136_exit_transfer/README.md). Independently reconstruct the velocity with a constant image origin and a separate least squares fit, and verify the history and joint readouts. Reused development offers.

| Feedback | Active seconds / 32 | Followed by any third | Active pairs | All active | Changed / restored hits | Preparation flags |
|---|---:|---:|---:|---:|---:|---:|
| No exit correction | 19 | 10 | 4 | 31 | 23 / 5 | 5 |
| Relative updating | 18 | 11 | 3 | 28 | 20 / 5 | 4 |
| Stationary first lesson | 17 | 10 | 4 | 27 | 20 / 4 | 6 |
| Stationary updating | 18 | 11 | 4 | 29 | 21 / 5 | 5 |

Updating with the stationary image estimated all 19 observed directions correctly with 5.1 mm/s mean absolute error. Freezing after the first lesson had one direction error in 19 observed exits and 5.2 mm/s error. With the updating controller, common active second strikes had 80 vs 123 mm/s mean absolute sideways speed compared with no correction. Only the first installation supplied another third contact. The controller lost two active seconds on 113611 and 113635. The total is across all active contacts, including isolated later ones. Matched rapid turns per second fell from 2.62 to 2.26 and measured jerk per speed rose from 647 to 658.

All missed 11 of 32 starts with no activation on four held trials. Median one, best five. Two updating and three first-only stationary traces remained open. Keep the measurement as a candidate. Decline the pitch update. Separate placement from maintaining vertical speed and the visibility needed to detect release. No hardware or table tennis claim.

Run `python -m scripts.continual.native_batch fixed_exit 0 1 2 3` then `python -m scripts.continual.fixed_exit_score`. Generation 353.22 and replay 91.86 Python CPU seconds.
