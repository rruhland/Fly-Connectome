# TT1900–01 · Which table estimates helped wrist-only bouncing?

**The full player reached 13, 12 and 13 consecutive verified flights at the 4.5 s cutoff. The cold player dropped the ball after one flight in each setting.** Both used the same online drift correction. Removing the table camera registration alone reproduced the three early losses. Registration alone was also insufficient with the rough arm and 0.5 rebound.

| Priors at release | G flights | H flights | I flights | First rise error, mm |
|---|---|---|---|---:|
| Full table calibration | 13 capped | 12 capped | 13 capped | 27.53 |
| Cold | 1 drop | 1 drop | 1 drop | 49.73 |
| Only table camera registration | 1 drop | 1 drop | 1 drop | 128.48 |
| Omit camera registration | 1 drop | 1 drop | 1 drop | 40.48 |
| Omit learned arm and lag | 13 capped | 7 drop | 13 capped | 43.43 |
| Replace table rebound with 0.5 | 9 capped | 6 drop | 9 capped | 182.80 |

The [plan](protocol.json) required at least two ten-flight runs for full and more than cold. All 18 runs earned the first flight. First rise error is the mean absolute deviation from 120 mm. Full rose 145.1, 146.6 and 151.0 mm, overshooting on all three. Cold rose 110.6, 56.3 and 196.1 mm, closer on G. Every physical loss was a table collision. Capped counts are censored. The 0.5 control with learned arm and camera rose 284.3, 249.9 and 374.2 mm initially. Its two nine-flight runs survived the full duration at a slower cadence.

The [higher rebound check](../tt1902_round_rebound/README.md) probes dependence on the 0.5 assumption. Effects interact. These leave-one-out comparisons cannot assign independent fractions of success to each estimate.

## What the player knew

Each release starts a fresh [TT1840](../tt1840_optical_drift/README.md) tilt learner. No earlier bounce examples, cross-release updates or table gameplay state enter the player. The controller design itself reflects earlier simulation experiments. We keep the corrected physical mount unchanged and provide only wrist RGB at 60 Hz, encoders and joint references during deployment. The external camera contributed to earlier table calibration. All players have the same task instruction, ready pose, height target, gravity assumption, paddle and ball dimensions, camera intrinsics, surveyed camera link chain and aperture, limit information, orange ball detector, monocular geometry, hand-designed controller and drift gains.

| Component | Full | Cold |
|---|---|---|
| Lens angle | TT1110 fit from eight table prefixes | TT1059 rough installer angle |
| Paddle motion | TT1065 optical body model and TT653 response, estimated 48 ms lag | TT1072 rough 25 cm arm, zero lag |
| Rebound | TT1711 table displacement estimate 0.821864 | Conventional TT1072 initialization 0.5 |

The cold actor bypasses the trained table player and loads no learned files. The evaluator separately checks source hashes. Each fresh release has a new synthetic combination of mass, contact stiffness, damping, friction, motor, drive and wind changes. The player sees no profile, seed or hidden physics. One release per profile cannot separate release and physics effects or establish reliability with new hardware.

## Verification

The [runner](../../scripts/experimental/tt1900_wrist_priors.py) reissues native commands to check flight awards, force records, motor commands and clearance. The [audit](../../scripts/experimental/tt1901_wrist_audit.py) reconstructs the wrist geometry, observations and commands from public silhouette centers, radii and encoder packets. It checks matching releases and identical sensor inputs through the first differing action. The [results](summary.json) contain all first rises and subsequent consecutive credits, endpoints, lag and update traces. The [tests](../../tests/test_tt1900_wrist_priors.py) also check the stripped full controller against the earlier TT1830 public command history.

From the repository root with the saved protocols and CPU 3 available, run

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1900_wrist_priors run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1901_wrist_audit
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1902_round_rebound run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1902_round_rebound report
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1900_wrist_priors.py
```
