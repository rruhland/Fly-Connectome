# CL442 · First drops without supplying ball height or location

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/reciprocal.py) · [Trial](../../scripts/continual/reciprocal_trials.py) · [Scoring](../../scripts/continual/reciprocal_score.py) · [Checkpoint](../cl448_table_snapshot/README.md)

For the 256 readable CL166 table contacts, subtract the midpoint of the observed incoming and departing velocities from all velocities, including the tool. In that frame incoming and departing ball velocities are opposite. Fit normal response using the incoming vector alone and fit transverse sensitivity from small reference rotations. The two coefficients are −.05077 and −.79312. These coefficients assume a reciprocal interaction when applied in the stationary arm frame. They do not require a subsequent bounce at a prescribed location. Compose them with CL413's table-trained motor as in CL432. Use the CL441 detector.

| Three seconds from release | Center | Combined changes, left |
|---|---:|---:|
| Table motor, online | 8* | 4 |
| Table motor, frozen | 6* | 4* |
| Cold motor, online | 4* | 4 |
| Stationary CL434 | 3 | 2 |
| Assisted CL414 in CL434 | 8* | 9* |
| CL434 height and placement request | 9* | 10* |

A star means still active when capped, including trials where the consecutive score already ended. Native reissue and clearance checks passed. The online arm passed the modest two-case screen. The hard case ties cold and frozen. The online fourth rises were 8.8 and 5.8 cm. Later contacts can fall short of the 4.5 cm criterion even when the ball stays on the blade. See [CL444](../cl444_repeat_gain/README.md).

**Remaining structure.** The controller receives no requested ball departure, height, landing location, tool pose or tool speed. It still starts in a supplied posture under the drop, returns toward that initial joint reference, estimates crossing of a level plane from a calibrated camera track and known gravity, and uses hand-designed projections and movement timing. Reciprocity is an explicit symmetry prior. The motor was learned from earlier games and assisted practice. This is not discovery of a new goal or broad generalization. The development scenes, design and results are known.

Use the CL432 environment and optional local profile with `python -m scripts.continual.native_batch reciprocal_trials 0 1`. Run `python -m scripts.continual.reciprocal_score` for CL442, CL444, CL445 and CL446. The latter scorer reports consecutive counts, fourth rise in cm, peak 50 ms speed in degrees/s, maximum horizontal impact radius in mm over credited contacts and whether time expired. Primary, 65.11 CPU seconds.
