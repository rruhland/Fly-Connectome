# CL096 · Predict the ordinary paddle height to decide whether to switch

[Protocol and timing amendment](PROTOCOL.md) · [Policy](../../scripts/continual/blade_router.py) · [Native replay](../../scripts/continual/blade_prediction.py) · [Scoring](../../scripts/continual/blade_score.py) · [Decisions](choices.json) · [Results](results.json)

**The original single-frame forecast with a learned blade estimate earned a replication.** It gained four legal returns, displaced two, and added two wins surviving all nine tests with no such losses. Both additional reliable wins were in CL087. The primary experiment combining two online predictors missed the gate and tied its frozen control. No online gain established. The other forecasters change the high motion as well as the choice. [CL097](../cl097_blade_credit/README.md) isolates feedback with the single-frame forecast held fixed.

| Forecast and blade learning | Switches | Contacts | Legal | All nine | CL087 / CL088 |
|---|---:|---:|---:|---:|---:|
| Ordinary TT2051 |0|28|18|12|6 / 6|
| Fixed CL079 above 1.04 m |18|30|18|12|8 / 4|
| Both predictors updated |12|31|18|13|7 / 6|
| Single, updated blade |14|31|20|14|8 / 6|
| Three-frame median, updated blade |15|30|21|13|7 / 6|
| Both frozen |13|32|18|13|7 / 6|
| Both cold |15|29|19|14|8 / 6|
| Both updated only on wins |12|31|18|13|7 / 6|
| Both updated only on faults |12|32|18|13|7 / 6|
| Actual gap for selection, diagnosis only |13|31|17|13|7 / 6|

The gap is estimated ball minus ordinary blade center height at y = −1.53 m. Choose the high stroke when the estimate exceeds 76 mm upward. Predict the ordinary blade with recursive ridge regression around 1 m using initial joints, reference differences, integrated planned commands up to the estimated crossing and over the last four ticks, and the forecast. Train on the 41 earlier observations, except cold. In the test sequence, predict first and learn only after choosing the ordinary action. The initial timing check found five cases where acting early could remove the observation for feedback. We revised the protocol before routing, discarded the shared-label screen and reran with separate learning histories.

On a switch, the corrected ball height and time replace those coordinates in the CL079 direct high movement. The ordinary motor, onset and prior wrist adjustment are fixed per historical shot. Single-frame switched on 12 of 13 inputs with a measured gap above 76 mm and two others. It preserved #33 and #40, two reliable original wins the fixed threshold displaced. Single-frame legal gains were #10, #11, #22 and #32 with losses #6 and #18. Reliable gains were #21 and #22. Removing #13 leaves all legal and reliable totals unchanged. These are counterfactuals on the same earned shots, with no estimate of subsequent rallies or a fresh-start median. The nine checks use identical commands under initial ball-height displacements from −1 to +1 mm. Early stopping follows CL089. Final decision and native jobs used 93.55 CPU seconds excluding startup and the superseded 86.00 CPU second timing screen.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# For regeneration use a clean output directory with PROTOCOL.md and no shots files.
# .venv/bin/python -m scripts.continual.blade_router
# .venv/bin/python -m scripts.continual.blade_prediction
.venv/bin/python -m scripts.continual.blade_score
.venv/bin/python -m pytest -q tests/test_blade_prediction.py
```
