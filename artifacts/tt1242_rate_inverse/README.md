# One additional legal return when the correction respects actuator limits

The larger correction recovered **one of seven** historical faults. It fell short of the target of two rapid saves and another on the separate historical games. All 26 previously legal responses among the 50 slow arrivals stayed outside the trigger. The corrected TT1205 games had no activations.

| Controller on seven warnings | Contact | Legal |
|---|---:|---:|
| Ordinary or unadjusted early movement | 0 | 0 |
| Larger drive change from TT1241 | 2 | 0 |
| Allocate joint rates for 35 mm | 1 | 0 |
| Allocate joint rates for up to 110 mm | 2 | 1 |

Keep the [earlier decision](../tt1241_early_center/README.md) and translation request. Use [TT653](../../scripts/experimental/tt653_body_feedback.py) to map rate changes to expected joint motion and [TT1065](../../scripts/experimental/tt1065_rotary_transfer.py) to map it to the paddle. A constrained least-squares problem limits both individual rates and cumulative joint references. Convert the resulting rates back to feedback drives accounting for the planned arm motion. The solver evaluates only a fixed linear system. It receives no court information or trial score.

On launch 15284 the estimated distance from paddle center was 137 mm under unadjusted early commitment, 86 mm with the earlier drive correction and 33 mm with the larger constrained rate change. The optical estimates use recorded encoders and the incoming arc. All 14 new trajectories were reissued and checked in native physics. The changed arrival was then played in [a complete historical game](../tt1243_early_game/README.md).

[Protocol](protocol.json) · [Results and hashes](summary.json) · [Implementation](../../scripts/experimental/tt1242_rate_inverse.py)

Run `python -m scripts.experimental.tt1242_rate_inverse run` with one BLAS and OpenMP thread, `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and core 1 available. Cached cases are reused.
