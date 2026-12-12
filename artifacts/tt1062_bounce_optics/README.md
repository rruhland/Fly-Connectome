# TT1062 · Passive releases and camera coverage

[Audit](../../scripts/experimental/tt1062_bounce_optics.py) · [Results and hashes](summary.json)

The same four passive releases, seeds 0–3, produced **4, 3, 3 and 2** credited bounces with identical physical events across all three camera choices. The arm held the initial joint references throughout. These stationary trials measure the passive baseline and optical quality. They do not measure skill acquisition.

| Camera choice | Estimates / controls | Median error | 95th percentile | Maximum |
|---|---:|---:|---:|---:|
| [Two fixed views](fixed.json.gz) | 319 / 323 | 0.37 mm | 0.92 mm | 2.21 mm |
| [Wrist and left](hybrid.json.gz) | 276 / 323 | 0.17 mm | 0.60 mm | 1.06 mm |
| [Wrist only](wrist.json.gz) | 276 / 323 | 0.92 mm | 3.33 mm | 33.68 mm |

Position error is Euclidean distance to the simulated ball center on controls with estimates. The evaluator reads native positions only after the camera calculation. Missing observations include the first control, clipped silhouettes and frames without an adjacent detection. Wrist-only ranging experiences larger errors as the ball becomes hard to see.

## Why the gripper board matters

The historical TT905 body carries the original TT20 board. At the level bounce posture the optical depth of the nominal ball center ranges from +145 mm at contact to +112 mm at 280 mm height. For the later TT1051 table-tennis remount it ranges from −20 mm to −248 mm. These negative depths put the ball behind that lens.

Both reconstructed table-tennis assemblies use the original TT19 paddle. Their standard CAD checks contain zero blade–gripper pairs within the held assembly. At reset the full-resolution fixed jaw has 2,073 mesh vertices inside the blade and the moving jaw has 527. [TT1064](../tt1064_clear_grasp/README.md) checks the revised paddle spacing.

To reproduce, run `PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 .venv/bin/python -m scripts.experimental.tt1062_bounce_optics` in the repository root.
