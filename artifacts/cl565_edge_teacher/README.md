# CL565 · New movements for the four fast wide failures

[Protocol](PROTOCOL.md) · [Training teacher](../../scripts/continual/edge_teacher.py) · [Verifier](../../scripts/continual/edge_teacher_score.py) · [Evidence](results.json) · [Replication](../cl566_contact_retest/README.md)

At each of the four [CL559](../cl559_pan_lead/README.md) terminal losses, start with the same historical command sequence, including its later revision. Compare a central proposal and 20 paired changes in reference displacement and speed across the five joints. Learn a local linear map from these changes to the offset at first contact and predicted departure error relative to a family of flights toward mid-table. Solve a regularized least squares problem for the next proposal. Repeat for six batches, 126 trajectories per teacher. The motion can change the time and depth of first contact. Misses increase the cost. Only observed native legal returns earn credit. This is offline teaching with privileged collision information and no backpropagation.

Use [CL201](../cl201_repeat_contact/README.md) to estimate the collision normal and material velocity on a finite disk. The plane control extends the flat face beyond the rim. The nominal control keeps the finite disk and fits each batch using only the original height. The other two fit a common motion across the original and both ±1 mm heights. All methods use all three heights for **final selection**. A stable movement must win at all three. Repeat the selected movement at those three heights and at ±.5 mm. The two intermediate checks did not participate in selection.

| Case | CL513 stable proposals | Joint disk | Nominal disk | Joint plane |
|---|---:|---:|---:|---:|
| 9978 | 0 | 0 | 6 | 48 |
| 11008 | 2 | 44 | 33 | 62 |
| 3081 | 1 | 40 | 20 | 5 |
| 9131 | 0 | 11 | 1 | 14 |
| Cases with a stable proposal | 2 | 3 | 4 | 4 |
| Selected movement passes five heights | — | 2 | 4 | 3 |

CL513 had a different budget and stopped some searches early. A single contact opportunity can produce dozens of nearby solutions. Count covered cases to compare teachers. The joint disk fit failed the criterion. It never found a stable 9978 movement and its 9131 selection failed at +.5 mm. Stop this joint fitting method. The nominal control warranted a separate coverage audit on other existing cases. No active learner, deployment search or change to the median.

Independent diagnosis and external code review by strike_scope. The [MuJoCo MPC robust planner](https://github.com/google-deepmind/mujoco_mpc/blob/main/mjpc/planners/robust/robust_planner.cc#L100-L156) averages valid perturbed rollouts. Here a failure in any height counts, and we use the worst geometric error to choose among stable candidates. Primary developed the native response fit and comparisons.

Run `python -m scripts.continual.native_batch edge_teacher 0 1 2 3` then `python -m scripts.continual.edge_teacher_score`. Reconstructed every search step from the stored native features and checked each selection. 152.23 CPU seconds including scoring.
