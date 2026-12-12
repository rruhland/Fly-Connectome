# Learning the rebound from a moving wrist camera

[Player](../../scripts/experimental/tt1115_rebound_error.py) · [Historical evaluation](../../scripts/experimental/tt1116_rebound_history.py) · [Plan](protocol.json) · [Results](summary.json) · [Prediction checks](../tt1117_rebound_checks/README.md) · [Tests](../../tests/test_tt1115_rebound_error.py)

[TT1094](../tt1094_sparse_controls/summary.json) sometimes lost the ball to the handle even while the wrist camera tracked it. TT1115 keeps the same sparse flight estimator, arm, timing and stroke. It changes how an observed return updates the next stroke.

Fit the descending arc to at most six observations and the rising arc to four. With common gravity their height difference is linear in time, giving a fractional contact tick. Reject intersections outside the observation bracket by more than one tick and weak or inconsistent reversals. Divide each horizontal velocity jump by the vertical jump to estimate an effective face direction. Infer an effective rebound coefficient from the vertical velocities relative to the requested paddle speed. Move a quarter of the way toward the observed discrepancy after each accepted reversal. The estimates include motor tracking errors and friction, so they need not be the physical face direction or material restitution.

The player receives timestamped monocular estimates from 30 Hz wrist RGB with 33 ms delay, plus 60 Hz encoders and references. Each release resets the player. The initial geometry and arm response come from [TT1065](../tt1065_rotary_transfer/summary.json) and the coefficient from [TT1066](../tt1066_collision_transfer/table_tennis.json). No bounce data enter the checkpoint. The design followed inspection of earlier failures. All seven releases per equipment setting were already played, the first three in TT1092–93 and the other four in TT1094.

The comparison uses seven-second survival. A plus sign means the ball remained in play when the run stopped.

| Player | Worn | Stiff | Survived |
|---|---|---|---:|
| TT1115 online | 5, 21+, 21+, 21+, 22+, 7, 22+ | 23+, 18, 23+, 23+, 23+, 23, 23+ | 10/14 |
| TT1094 frozen | 15, 16, 22+, 21, 7, 17, 13 | 21+, 21+, 21+, 21+, 21+, 21+, 21+ | 8/14 |
| Cold online | 1, 3, 4, 1, 3, 2, 1 | 1, 3, 2, 1, 3, 4, 1 | 0/14 |

Cold uses TT1072's nominal arm and no learned delay, starts at a neutral coefficient of 0.5 and uses the same online update. The TT1094 frozen player never saves new parameters, but the sixth sample still briefly changes the predicted flight using a fresh gravity estimate. The [strict comparison](../tt1118_strict_pairs/README.md) fixes that issue. TT1115 reached the prespecified 10-survival gate for running controls and gained two survivals against the original frozen control. The effect varied by setting. Relative to that control, online learning gained four worn survivals and lost two stiff ones. The stiff 23-bounce loss ended at command 417 of 420.

All 42 histories reproduced their commands from the public inputs. The eight earlier TT1094 frozen tapes were reused after this check. Independent physical replay verified all 563 awards and at least 2.49 mm blade-to-gripper clearance. Replay did not render RGB again. These historical runs test an engineered response update in simulation. They cannot establish robustness on new releases or hardware.

To reproduce from the repository root with the existing protocol and artifacts, use the project Python environment.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1116_rebound_history run carry
.venv/bin/python -m scripts.experimental.tt1116_rebound_history run frozen cold
.venv/bin/python -m scripts.experimental.tt1116_rebound_history report carry frozen cold
.venv/bin/python -m scripts.experimental.tt1117_rebound_checks report
.venv/bin/python -m scripts.experimental.tt1118_strict_pairs run
.venv/bin/python -m pytest -q tests/test_tt1115_rebound_error.py
```

The [completed strict comparison](../tt1118_strict_pairs/summary.json) reached **11/14** survivals with all response parameters fixed. On these releases the adaptive player beat cold but showed no survival advantage over strict frozen.
