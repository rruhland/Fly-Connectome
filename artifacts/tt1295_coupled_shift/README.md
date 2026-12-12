# First drop with a changed ball, actuator and wind

Both camera arrangements sustained 31 verified flights in ten seconds. The frozen controls also survived, with 27 each. More bounces in a capped trial can simply mean less time aloft.

| Observation | Online | Frozen | Nominal arm |
|---|---:|---:|---:|
| [External and wrist](hybrid.json) | 31 | 27 | 1 |
| [Wrist only](wrist.json) | 31 | 27 | 1 |

All six trials used one release and the [TT1290 endpoint](../tt1290_oblique_streaks/oblique-05.json.gz) after 56 table returns. The starting checkpoint contains no bounce trials. Nominal retains the camera registration, replaces the learned arm with simplified kinematics, assumes zero lag and starts rebound at 0.5. It can update online. This is a joint ablation of multiple priors. The frozen player retains the fitted table priors and visual feedback. It disables parameter updates. Earlier bounce studies informed the controller design. The player receives a supplied task, pose, calibrated cameras, ball size and 12 cm rise target.

The [protocol](protocol.json) combines a 14% heavier ball, higher contact stiffness, lower damping and friction, lower motor gain and strength, higher armature, sampled actuation, backlash and gusts. These synthetic settings were hidden from the controller. Each compressed file includes both checkpoints, commands, a digest of rendered observations in the top-level rgb field and a physical reissue with flight and motor checks. Minimum measured CAD clearance exceeded 2.50 mm. The reissue checks mechanics independently of rendering. It does not verify real hardware.

The height difference seen here motivated [new wrist releases](../tt1297_height_pairs/README.md). [Table retention](../tt1296_shared_revisit/README.md) used the hybrid drop.

[Runner](../../scripts/experimental/tt1295_coupled_shift.py) · [Tests](../../tests/test_tt1295_coupled_shift.py)
