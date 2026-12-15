# CL205 · Better arm prediction alone did not rescue enough returns

[Protocol](PROTOCOL.md) · [Feedback](../../scripts/continual/center_control.py) · [Native trials](../../scripts/continual/center_control_trials.py) · [Recount](../../scripts/continual/center_control_score.py) · [Results](results.json)

**Keep CL161 unchanged.** Use the CL204 arm model trained once per practice arrival. A public forecast schedules one update about eight control intervals before the projected crossing. Predict how the original command will move the blade. Translate the blade toward the anticipated contact within a 30 mm limit, penalizing changes in orientation with the learned optical pose Jacobian. A three-step ramp and controller limits bound each joint command. This response considers a single trajectory and has no access to the simulated ball or upcoming observations.

| Method | A legal / stable | B legal / stable | Nominal gained / displaced vs original |
|---|---:|---:|---:|
| Original | 12 / 9 | 19 / 14 | 0 / 0 |
| Fixed pursuit | 12 / 9 | 18 / 15 | 2 / 3 |
| Stock practice | 12 / 9 | 20 / 16 | 2 / 1 |
| Varied practice | 12 / 10 | 20 / 14 | 2 / 1 |

The varied prediction changed 15 of 23 commands on A and 21 of 29 on B. Of the 11 and 16 changed efforts that hit with both varied and original, nine and eleven moved inward. Median radius fell 4.50 and 1.57 mm. Only one additional contact resulted, index 154, which still failed. Both stock and varied practice restored 119 and 134 and displaced 111. The varied predictor missed the required gain on A and tied stock overall. The more accurate forecast from CL204 does not establish better behavior.

All 52 baseline encounters and awards reproduced. The earliest recorded approach was at least 5.62 ticks after the scheduled decision. Reusing recorded packets and perturbing initial ball height tests sensitivity of fixed commands. A full trial would need fresh camera acquisition and new replies. Stable means legal at nominal and both ±1 mm offsets. The model stayed frozen after training. No online credit or streak claim.

Run center_control_trials to regenerate the 624 branches in the CL161 environment. Recount with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.center_control_score`. CPU 17.65 seconds excluding imports.
