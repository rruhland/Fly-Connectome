# TT501 · Acquiring a stronger early approach on the TT487 arm

**One early movement saved a real eighth ball and extended the point from 7 to 13. The movement family was not reliable enough to deploy.** It saved one of nine tested misses but broke all four protected returns under every tested variant. The release-excluded reward learner kept all 13 incumbent points unchanged. The 16 independent assessment points remain sealed and unopened.

TT498 improved the prediction of a small late correction without protecting previously legal returns. TT501 tests a different action family on the stronger TT487 residual actor. Most of this actor's faults already touch the paddle. The aim was to reach a *different useful body state* before contact, not merely reduce ball-to-blade distance.

The experiment changes the incumbent's own instantaneous paddle equilibrium at an earlier public visual cue. It uses current encoders, current camera ball bearing and depth, and a camera-calibrated learned Jacobian. Four full-amplitude whole-arm approaches advance or load the blade differently in position and face orientation. The additional target decays on current optical progress, handing the finish back to the same direct TT487 policy. There is no target flight, chosen native interception clock, teacher, hidden spin, queued trajectory, or searching forward in the learner. Earlier TT453 drove an additive relative velocity toward the ball. TT501 instead shifts the functioning incumbent's existing equilibrium and awards only what it physically does in the resulting rally.

Thirteen archived TT487 points were explicitly reclassified as development before any new branch was played. Nine target receipts initially failed (eight touched, one untouched); four are originally paid controls, two each compact and lateral. The original point's entire signed action tape, physical event tape and placements reproduced exactly. All 13 had the early cue. The first replay-to-audit boundary once compared an in-memory native tuple/list representation with JSON and stopped; reading the already saved tapes verified equality, and the reproducible wrapper normalizes that interface without changing the source plan or any assigned physical comparisons.

Each candidate is matched through the true incoming and every previous issued command. It changes just that receive. Every branch finishes a real point under the same qualified TT478 opponent. Legal success includes a legitimate return the opponent cannot answer. Physical powered answers, early motion evidence, and subsequent whole-point score are retained separately. A public, release-excluded local reward readout gives priority to actual legally earned differences plus clipped continuation and discounts modes that broke previously paid controls. No release ID, native landing lane or score is presented to the actor at deployment.

## What the early movements actually did

| Early action | Full physical branches | Exact failed target converted to a powered return | Exactly paid target lost | Score change over the thirteen whole points |
|---|---:|---:|---:|---:|
| Opposite-side loading | 13 | 0 | 4 | −21 |
| Advance along observed bearing | 13 | 1 | 4 | −15 |
| Lowered rearward approach | 13 | 0 | 4 | −21 |
| Raised forward approach | 13 | 0 | 4 | −21 |

All 52 branches changed the actual command materially, with median 120 mm maximum attained blade-center difference across the 4-, 8- and 12-clock samples. In the 23 branches with a genuine blade contact, the median first substantial change was 20.9 clocks before impact. The last substantial change was 4.6 clocks before impact, and no branch with a measured impact had a material change afterwards. Twenty-six games ended out, five on fixture contact, twelve own-half and nine floor. The failure is not that the arm never moved, nor that all branches simply remained untouched. Total native CPU for checks and acquisition was 786 seconds across two workers.

On `12725`, the same middle eighth ball touched in both branches. An advance along the measured bearing changed the attained blade by 70 mm within the first 12 clocks. The contact occurred 48 mm deeper along the table view and 12 mm lower. The actual outgoing forward/upward velocity changed from **3.61/1.97 to 2.87/3.51 m/s**. TT487 had been back in control for five clocks. That changed stroke landed and received a powered reply, after which the point reached 13 instead of ending at 7. All other tested early variants left the target ball unreturned. The paired commanded native replay checked all 7 and 13 powered replies, 16,872 CAD samples, nearest 15.05 mm, no penetration. The six added returns include different subsequent deliveries, not six independently corrected balls.

**Decision** · No learned policy advances. In whole-release cross-fit the fixed readout chose none of these moves, kept all 107 earned control returns, and learned no transferable choice. That is compatible with having one genuine worthwhile maneuver, not with broadly knowing when to use it. A useful follow-on is to try a stronger acquired teacher *physically* guiding only the early prefix from a corresponding TT487 state, and keep a lesson only when the unassisted TT487 finish pays. A successful full teacher stroke or an unissued suggestion would not settle whether its preparation is compatible with this direct finisher. Another sweep of these four displacement patterns is not indicated.

## Reproduce

Use the project environment with `PYTHONPATH=.:src`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MUJOCO_GL=egl`.

```sh
python -m scripts.experimental.tt501_course_resume --cores 2 4
python -m scripts.experimental.tt501_physical_review --proof --core 4
python -m pytest -q tests/test_tt501_early_equilibrium.py
```
