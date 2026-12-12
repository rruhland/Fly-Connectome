# TT1140 drive and airflow challenge

[TT1140](../../scripts/experimental/tt1140_drive_air.py) changes the path from the integrated command to the position servo and the force law for a spinning ball. It retains TT1060 scoring, the original torque envelope, Earth gravity, the same MuJoCo contact solver, the 115 g paddle with the TT1064 extended neck and the TT1056 diagonal camera supports. The two assignments are synthetic stress tests. The extra constants have no hardware fit.

| Setting | Servo poll frequency | Base response time | Base half-play | Air speed | Direction from +x | Frequency |
|---|---:|---:|---:|---:|---:|---:|
| geared | 120 Hz | 12 ms | 2 counts | 0.06–0.18 m/s | 25° | 0.65 Hz |
| draft | 240 Hz | 5 ms | 0.75 counts | 0.40–1.04 m/s | 155° | 0.42 Hz |

## Physical assumptions

At each poll, the five moving axes receive targets rounded to 1/4096 of a turn and clipped to their joint limits. The transmitted target stays inside a clearance band around each received target. If already inside, it holds its value. A full reversal from one engaged side takes twice the half-play to engage the opposite side. This models lost travel at the reference input. It leaves the simulated gears rigid under external load. The half-play factors for pan, shoulder, elbow, wrist flex and roll are 1, 1.25, 1, 1.5 and 0.75. At 480 Hz an exponential filter follows the transmitted target with time constants scaled by 1, 1.2, 1.1, 0.9 and 0.8. Each update is a convex combination of two in-range goals. The gripper is unchanged.

Horizontal airflow varies sinusoidally from the mean speed at release. With air-relative velocity **v**, speed *s*, angular velocity **ω** and radius *R*, drag uses the TT29 quadratic coefficient. Magnus lift uses the TT29 low-spin slope times *s* / √(*s*² + *R*²‖**ω**‖²). This keeps lift perpendicular to **v** and bounds its magnitude by mass × slope × *s*² / *R*. Both forces vanish at zero air-relative speed. Spin decay is unchanged. Airflow is spatially uniform and unaffected by paddle motion.

The player sees the usual integrated request, encoders and optical input. The evaluator records the physics constants and a SHA-256 digest over internal servo goals and aerodynamic forces at each solver step. The repeated command audit compares these with a fresh court. TT1063 and TT1091 independently count the flights and measure clearance. Replay skips RGB. The enclosing experiment must apply the common physical assembly contexts, supply the table lens and optical calibration, and check its own view and release assignment.

## Zero-command check

[TT1141](../../scripts/experimental/tt1141_neutral_drive.py) uses one matched neutral release, 1140999999, separate from the 24 reserved seeds per case in [summary.json](summary.json). No player or images entered this check. On the same release, first contact x was +0.74 mm in geared and −1.84 mm in draft. Both earned three passive flights before losing the ball. The [command tapes](neutral.json.gz) reproduced exactly on reset and fresh reissue. The closest blade-to-gripper gap was 2.568 mm over 1,383 total geometry samples. This exercises airflow and replay. Unit tests probe the drive response separately from the arm.

From the repository root, use the project Python environment with the repository and src on PYTHONPATH.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.experimental.tt1141_neutral_drive
PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_tt1140_drive_air.py
```
