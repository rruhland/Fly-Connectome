# CL974 · Why more simulated camera variation alone fell short

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/wrist_invariance.py) · [Results](results.json)

**Adding image position reduced error on shifted mounts. The learner still confused a tilted camera with a different grip.** No general first-drop claim. Keep online correction as a control under stable displacement.

Each CL973 training release now has four extra empty wrist views. The lens moves ±6 mm in height and ±10 mm in depth. All views share the original optical lesson. This makes 120 views from 24 training releases with 22 usable outcomes. Fit a second linear model at equal exposure using both shape ratio and the displacement of the ellipse center from image center along its minor axis. Neither position estimate requires camera metadata. Check that all overlapping measurements reproduce CL973.

| Evaluation | Original shape MAE | Expanded shape MAE | Shape and position MAE | Room entries within 1°, frozen / online |
|---|---:|---:|---:|---:|
| Original mount dimensions | .38° | .93° | .69° | 4 / 5 of 8 |
| Shifted dimensions | 2.73° | 1.43° | .77° | 6 / 7 of 8 |
| Reversing shift | 2.67° | 1.43° | .85° | 5 / 3 of 8 |
| Reversing plus ±3° pitch | 2.54° | 1.43° | 1.45° | 7 / 5 of 16 |

All error columns use frozen estimates and include missed shapes. No angle labels during fitting. On the pitch challenge four of 64 shapes were missing. Each pitch sign is applied to the same 32 reset examples with memory initialized separately. The 16 room entries reuse eight situations. The online correction improved mean later error from 1.47° to 1.11° there while hurting first room entries. This sensitivity motivates an independent reference for camera rotation. A visible gripper or a prior view of the same mounting may help. No new physical trajectories or actions.

Run `python -m scripts.continual.wrist_invariance` with CL972 dependencies. 32.27 Python CPU seconds.
