# CL1716 · Does an unlabeled memory help on recorded hardware?

**The shared learner protected old predictions and still trailed a learner kept on the real arm.** Prediction error on 18 real movements fell from 2.405 to 1.163 encoder counts vs updating one model with every observation. Using only those real movements reached 1.094. The earlier nonlinear model on the same real records reached .839. No change to the arm, motor or recorded outcomes.

[Protocol](PROTOCOL.md) · [Source](../../scripts/continual/recorded_reentry.py) · [Data and summaries](results.json.gz) · [Follow-up using nonlinear estimates](../cl1717_nonlinear_recall/PROTOCOL.md)

Construct a new order from already observed movements. Start with [CL1707](../cl1707_interleaved_pitch/README.md) native table commands for 12 launches, then six active movements on a [CL1709](../cl1709_plant_switch/README.md) simulated arm, then five recorded physical movements from the [public Desk 65 extract](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). Repeat with distinct blocks of commands, using 5, 5, 4 and 4 physical movements in order. The simulator changes setup between groups. One shared model bank receives only movement boundaries, changes in issued angles and measured motion. Predict each new three-axis measurement before updating. The recorded arm has no prior Ready packets here. All roles see the same history within each source they use.

| Prediction method | First interval on Desk | First five | Whole Desk | Whole simulated bounce | Whole table |
|---|---:|---:|---:|---:|---:|
| Pooled | 7.949 | 3.992 | 2.405 | 1.564 | .769 |
| Prior reset each movement | .319 | 1.827 | 1.292 | .488 | 3.294 |
| Recent winner and fresh response | .256 | 1.492 | 1.224 | .451 | .763 |
| [Full bank](../cl1711_predictive_switch/README.md) | .269 | 1.308 | 1.163 | .435 | .636 |
| Independent bank per source | .169 | 1.170 | 1.094 | .418 | .633 |
| Table and Desk bank | 2.346 | 1.612 | 1.201 | — | — |
| Simulated bounce and Desk bank | .252 | 1.307 | 1.163 | — | — |
| [CL1313](../cl1313_servo_state/README.md) on Desk | .083 | .807 | .839 | — | — |

All errors are means of absolute errors across pitch axes and observed intervals, then averaged over movements. One count is 360/4096°. The full bank lost to an independent bank on all three sources. It remained worse on Desk after removing any one physical block. It started with 1.173 counts over the first hardware recording vs 1.146 from the table prior alone. This fails the transfer test.

## Recalling earlier physical experience

Hide all dormant responses at the beginning of each return to the real arm on an otherwise identical copy. Full beat this intervention on all three movements. The first interval alone was worse on average, .585 vs .515 counts. The following eight later records include short and interrupted histories. The measured duration and range of commands in the extract differ from the simulations.

| Desk attempt | Full | Dormant hidden | Desk bank | CL1313 on Desk |
|---|---:|---:|---:|---:|
| 46 | .997 | 1.028 | .887 | .604 |
| 51 | 1.090 | 1.186 | .966 | .876 |
| 52 | .662 | — | .655 | .532 |
| 53 | .956 | — | .939 | .641 |
| 54 | .966 | — | .966 | .763 |
| 55 | 1.470 | 1.733 | 1.304 | 1.094 |
| 56 | 1.107 | — | 1.099 | .971 |
| 57 | 1.336 | — | 1.333 | .973 |
| 58 | .740 | — | .740 | .519 |

For comparison with the original CL1313 calculation, weighting the eight later movements by their number of observations reproduced .06946483° mean absolute error exactly. Reconstructing absolute writes by summing differences initially yielded .06943393° because the nearest-neighbor calculation is sensitive to rounding. Reuse the original decimal targets for this comparator. The shared linear banks consume differences directly.

Run `python -m scripts.continual.recorded_reentry` in the [CL1709 environment](../cl1709_plant_switch/README.md#reproduce) with the output absent, parent studies intact and the public real-bouncing object available. CPU 4.19 s for the saved run, excluding the initial failed reference check.
