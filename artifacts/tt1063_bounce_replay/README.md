# TT1063 · Command replay and contact audit

[Independent check](../../scripts/experimental/tt1063_bounce_replay.py) · [Results](summary.json) · [Per-impact evidence](flights.json.gz)

All 1,875 controls across 11 trials reproduced the original RGB digests, observations, encoder readings, targets, timing, motor audit and physical events. Of 96 separate paddle contacts, **76** qualified as bounces. The independent count matched every credited impact and apex timestamp. It calculates separation analytically from a sphere and a finite cylinder. Every credited flight rose at least 58.1 mm, attained a surface gap of at least 40.5 mm and flew for at least 106 ms before its apex.

| Source | Condition | Verified scores |
|---|---|---|
| TT1068 carry | Native | 3, 5, 4 |
| TT1068 carry | Loaded | 1, 1, 1 |
| TT1068 carry | Light | 7, 3, 7 |
| TT1070 first loaded | Wrist and left | 22 at the 420-control cap |
| TT1070 first loaded | Wrist only | 22 at the 420-control cap |

Across 14,987 full-CAD samples, including reset and each solver step, the minimum standard nonadjacent clearance was +18.60 mm between shoulder and clamp. An extra check found that the original TT19 blade intersects the adjacent gripper by up to **3.50 mm**. The standard pair list excludes this held assembly. Direct inspection of full-resolution mesh vertices at reset confirms interference. [TT1062](../tt1062_bounce_optics/README.md) checks the earlier table-tennis mountings. [TT1064](../tt1064_clear_grasp/README.md) repeats the two loaded starts with positive clearance.

To reproduce, run `PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 .venv/bin/python -m scripts.experimental.tt1063_bounce_replay` from the repository root.
