# CL093 · Reaching the ball at the blade edge did not earn a return

[Protocol](PROTOCOL.md) · [Constrained solver](../../scripts/continual/low_face.py) · [Native rehearsal](../../scripts/continual/low_face_trials.py) · [Scoring](../../scripts/continual/low_face_score.py) · [Results](results.json)

An independent review identified a possible blind spot in the teacher. It excluded targets more than 65 mm from the blade center. The face radius is 76 mm. Case 7 looked particularly close, so we tested that hypothesis on the original saved states.

**All 18 edge-targeted trials touched the ball. Sixteen sent it forward. None scored.** These trials were on two inputs. Some solutions from the two starts were almost identical. Target radius is a property of the plan. Actual motion can move contact well inside or outside it. For example, the six outer-band attempts on case 7 reached projected radii of approximately 39–87 mm.

| Miss below paddle | Geometry only, mm | Interior aim, mm | Full table aim, mm | Trials | Legal | All nine |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 75.1 | 166.8 | 164.5 | 0 | 0 | 0 |
| 2 | 0.0 | 77.4 | 73.9 | 12 | 0 | 0 |
| 7 | 0.0 | 66.8 | 63.6 | 12 | 0 | 0 |
| 19 | 0.2 | 59.9 | 56.1 | 12 | 3 | 2 |
| 30 | 55.8 | 148.2 | 146.7 | 0 | 0 | 0 |
| 36 | 0.0 | 101.1 | 98.2 | 0 | 0 | 0 |

Minimum in-plane separation found by two local starts, before static clearance filtering. Trials count nominal alternatives only. The best interior-aim solution reached the shoulder's lower limit on all six. The approximate return constraints narrowed the options considerably beyond touching the ball. The known CL089 control for #19 also passed all nine checks. No other below-blade miss gained reliable coverage. Case 13 appeared low to the forecast but passed above. Case 34 struck the fixture. Both are outside the six.

**Method.** All 15 lower shallow CL089 replies. The privileged diagnostic varies time on the actual post-bounce flight, five joint angles and face speed. It minimizes distance to center at a front-face crossing under joint travel limits. The two aim conditions add estimated impulse, lever capacity, net and landing constraints. Only radius up to 76 mm and static clearance within the previous 3 mm numerical tolerance proceed to motion rehearsal. Two rate choices and three tick offsets yield six trials per selected proposal. Nominal wins undergo both 1 mm shifts, followed by six interior shifts on endpoint survivors.

All control awards matched. Across 168 new movements, 59 were nominally legal and 52 passed all nine checks. Those 52 came from just six different balls, including three original wins. The search found no return-constrained option for case 4 even though the original arm won. Failure to find a pose cannot establish physical impossibility or justify excluding the shot from the opponent. The search uses native and future information and supplies no deployed actions. CPU time was 87.32 worker seconds for the diagnostic with 660 native assessments including controls and checks.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.low_face_trials
.venv/bin/python -m scripts.continual.low_face_score
.venv/bin/python -m pytest -q tests/test_low_face.py
```
