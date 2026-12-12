# TT1064 · Blade clearance at the gripper

[Method](protocol.json) · [Code](../../scripts/experimental/tt1064_clear_grasp.py) · [Measurements](summary.json) · [Flight evidence](flights.json.gz)

The [inherited gripper interference](../tt1063_bounce_replay/README.md) disappeared after seating the same blade 6 mm farther down the same handle. Both camera arrangements again reached **22 bounces in 420 controls** using the unchanged TT1069 policy on the first loaded TT1070 release. Both runs ended at the seven-second cap with the ball still in play. This repeats a known release with fresh controller state.

| View | Trial | Minimum blade clearance |
|---|---|---:|
| Wrist and left | [Command and observation tape](loaded-hybrid.json.gz) | 2.532 mm |
| Wrist only | [Command and observation tape](loaded-wrist.json.gz) | 2.528 mm |

The adjustment moves the blade center from 92 mm to 98 mm along the paddle shaft. Its radius, thickness, handle, jaw weld and component masses are unchanged. The nominal paddle weighs 115 g, or 161 g in this loaded profile. MuJoCo recomputes the combined center of mass and inertia. The player receives the same public objective and starts from the same table-tennis learning state.

Independent command reissue reproduced the camera observations and all 44 awards. The full-resolution gripper meshes had no vertices inside the blade at reset. The minimum blade-to-gripper clearance stayed above 2.52 mm across 6,722 CAD samples. The minimum nonadjacent clearance was 18.60 mm. Handle retention still uses a simulated weld. These tests establish simulated clearance and do not establish hardware performance.

Use `with longer_neck():` around world construction or around geometry creation for independent replay. Earlier command tapes use the original geometry. To regenerate the two corrected trials from the repository root, run `PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 .venv/bin/python -m scripts.experimental.tt1064_clear_grasp`.
