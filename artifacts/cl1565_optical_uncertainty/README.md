# CL1565 · Was the first revision implausible?

[Protocol](PROTOCOL.md) · [Rule](../../scripts/continual/optical_uncertainty.py) · [Decisions](../../scripts/continual/optical_uncertainty_schedule.py) · [State capture](../../scripts/continual/optical_uncertainty_states.py) · [Native evaluation](../../scripts/continual/optical_uncertainty_native.py) · [Scoring](../../scripts/continual/optical_uncertainty_score.py) · [Transfer](transfer.json.gz) · [Results](results.json) · [Tests](../../tests/test_optical_uncertainty.py)

**On the original 48 approaches the learned check preserved every nominal and stable win. Freezing its extra practice yielded the same totals.** This fails the requirement for an improvement over fixed practice, so CL1565 stopped before complete games. Separate downstream checks followed in [CL1571](../cl1571_packet_gate_games/README.md) and [CL1574](../cl1574_packet_reply/README.md).

The rolling player revises after four reads only for a short initial history. Keep that action unless its forecast lies outside a radius learned from the errors of [CL1561](../cl1561_packet_calibration/README.md)'s independent packet calibration. In that case feed the raw read-four forecast to the usual motor. Use the calibrated forecast to decide when to change. Keep the change itself independent of the extra fit.

Before each optical write, record the maximum absolute error in x, z and time scaled by 30 mm, 30 mm and 10 ms. The radius is the error at rank ceil(.9(n+1)) among earlier errors. Retain the original action when there are fewer than nine. This is an empirical heuristic. Ordered and related camera samples need not give 90% coverage. Every condition keeps the original rolling optical learner. Practice means 93 CL486 arrivals. Freeze, restart or continue only the extra optical check.

## Prior wins and transfer

Stable means legal at nominal and both ±1 mm. The first columns cover the 48 CL1561 cases. Transfer covers the 19 eligible CL930 approaches and six CL1102 approaches in separate development games. Changed counts non-rolling choices. Losses compare with rolling by individual approach.

| Rule | Changed | Nominal | Stable | Lost nominal / stable | Transfer changed | Nominal | Stable | Lost nominal / stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling | 0 | 30 | 28 | 0 / 0 | 0 | 16 | 16 | 0 / 0 |
| Unit gain | 48 | 31 | 29 | 2 / 2 | 25 | 18 | 17 | 0 / 0 |
| Always raw | 48 | 34 | 32 | 2 / 2 | 25 | 21 | 21 | 0 / 0 |
| Always calibrated | 48 | 32 | 29 | 2 / 3 | 25 | 21 | 21 | 0 / 0 |
| Practice and updating | 9 | 33 | 32 | 0 / 0 | 6 | 21 | 21 | 0 / 0 |
| Frozen practice | 9 | 33 | 32 | 0 / 0 | 6 | 21 | 21 | 0 / 0 |
| Updating from zero | 4 | 31 | 29 | 0 / 0 | 5 | 20 | 20 | 0 / 0 |
| Freeze radius | 9 | 33 | 32 | 0 / 0 | 6 | 21 | 21 | 0 / 0 |
| Freeze predictor | 9 | 33 | 32 | 0 / 0 | 6 | 21 | 21 | 0 / 0 |
| Calibrated if rejected | 9 | 31 | 30 | 1 / 1 | 6 | 21 | 21 | 0 / 0 |

**The check gained eight nominal returns across the 73 approaches.** The gains were on 15662, 8941, 12364, 9405, 5061, 6285, 5031 and 4800. All survived both perturbations. All eight were the first changed approach within their game. On the first changes in the original group, legal awards rose from two of eight to five. Transfer rose from one of six to six. The ninth stable gain was an existing nominal success on 4099, after another change in the same recorded game. This later opportunity could change if the earlier edit were played.

The frozen and ongoing extra learners made identical choices on all 73. The three CL1558 cases all kept the previous response. On 5203 the distance was 1.317 against a radius of 1.640. Substituting the raw observation unconditionally would have rescued that return and two other nominal faults there. It also displaced earlier wins elsewhere. [CL1569](../cl1569_optical_practice/README.md) checks the roles of earlier learning and the decision rule separately.

On the 48 original approaches contacts stayed at 41. Mean scaled absolute optical error fell .734 to .551. Joint command variation rose 3.321 to 3.343, while measured velocity variation fell 23.26 to 23.13. On transfer contacts rose 21 to 23 and optical error fell .801 to .450. Command variation fell 2.923 to 2.902 and measured velocity variation 21.18 to 20.74. Measures use the same common prefix convention as CL1561.

## Reproduce

Read the original public records in order. Recompute past labels and reject changed command prefixes. Preserve the inherited assisted forecast and direct stored motion. No online arm simulation or new teacher. Native evaluation verifies four direct options on the transfer cuts across all three heights. Routed choices reuse those outcomes. The original five panels use CL1561 trials including its removal of the late edit on CL1558. These results concern local awards only. A changed return would alter the next incoming ball, recovery and subsequent updates.

Rebuild in a disposable checkout without generated CL1565 outputs. Recorded CPU was 266.26 seconds to recover CL930 cuts, 32.21 for native evaluation and 2.40 for scoring. Process totals including startup were 278.63, 41.52 and 2.64. Scoring and tests can reuse committed cuts and trials.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -m scripts.continual.optical_uncertainty_states
taskset -c 1 .venv/bin/python -m scripts.continual.optical_uncertainty_native
taskset -c 1 .venv/bin/python -m scripts.continual.optical_uncertainty_score
taskset -c 1 .venv/bin/python -m pytest -q tests/test_optical_uncertainty.py
```
