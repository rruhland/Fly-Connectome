# TT1530 · Does calibration with gentle table feeds improve the first bounce?

**Keep the TT1066 game estimate.** The estimate from the corresponding paddle's gentle table feeds reduced absolute first-rise error on one of eight pairs, tied twice and increased it five times. All 16 simulated drops overshot the 120 mm target.

| Paddle setting | Gentle feed estimate | Error with gentle feeds | Error with TT1066 |
|---|---:|---:|---:|
| Soft | 0.73276 | 29.0 mm | 24.5 mm |
| Firm | 0.75887 | 36.0 mm | 34.2 mm |

The [protocol](protocol.json) required at least a 10% reduction in mean absolute error on each setting. The same four release vectors were used on both settings. Only four independent launch seeds were tested. The nominal [TT1510](../tt1510_gentle_feed/summary.json) median of 0.77090 was already close to [TT1066](../tt1066_collision_transfer/table_tennis.json) at 0.76954. This test used the two modified [TT1511](../tt1511_table_response/summary.json) paddles.

## What changed in the stroke

Both feed estimates were lower, so the controller generally requested more upward drive. Commands changed by the control interval containing first touch in seven pairs. On the first soft release, the initial requested vertical speed increased from 0.016 to 0.058 m/s and the ball rose 174.4 mm versus 158.1 mm. On the fourth firm release both players reached the −0.04 m/s floor on every precontact request, and both achieved 132.9 mm. On the second firm release a small last command difference left the same 177.3 mm rise.

A stationary table paddle provides a response estimate near impact speeds relevant to bouncing. That estimate alone left a large error in the vertical stroke. The table feeds did not calibrate how much vertical speed the moving paddle actually achieves at touch under this drive. These comparisons cannot separate errors in optical speed, timing, motor response or collision estimation.

## Scope and checks

The [runner](../../scripts/experimental/tt1530_feed_transfer.py) recomputes each median from four table tracks and joint histories. The evaluator carries each calibration into the corresponding simulation with the same paddle contact settings and nominal ball. It changes the sampled drive, motor strength, gain, armature and gusts. The player receives no mechanics labels. Both arms begin with the TT1290 table history and zero bounce updates, and differ only in the response estimate. The controller and target are supplied. Parameters stay fixed through 32 commands. Only the first contact's awarded rise counts.

TT1511 uses a stationary reference and two fixed table cameras. The drop uses the corrected TT1295 assembly, its wrist and left RGB cameras, encoders and servo references. This tests transfer of a scalar estimate between fixtures. It does not demonstrate calibration with the same onboard camera or autonomous discovery of the bounce task.

All 16 first contacts earned a verified flight. Fresh native command reissue checked forces, contacts and clearance. The [review](../../scripts/experimental/tt1531_feed_review.py) reconstructs every motor command from public optical and body packets and checks matching inputs through the first differing action. The [results](summary.json) include the individual requests, first rises and receipt hashes.

From the repository root with CPU 1 available, use the saved protocol.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1530_feed_transfer run 1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1531_feed_review
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1530_feed_transfer.py
```
