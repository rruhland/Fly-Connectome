# TT1075 · SO-101 physics challenge

[Named worlds](../../scripts/experimental/tt1075_held_physics.py) keep TT1060's six rate commands, 60 Hz control, 480 Hz physics, joint limits, initial posture, optics, release sampler and referee. Give the player only the public observations. Physics configuration, native state, events and the assigned seed stay with the evaluator. Use the same seed across profiles for each comparison.

The screen roster has 24 seeds beginning at 1075000000 for native, loaded and light. The separate confirmation roster has 48 seeds beginning at 1075900000 for native, worn and stiff. These are reserved assignments. The [bench data](bench.json) report mechanical checks only and do not imply any releases were scored. For a fresh confirmation, freeze the player before using the second roster.

| Profile | Gravity (g) | Ball (g) | Paddle (g) | Delay (ms) | Torque limit (% of native) | Drag / mass (1/m) | Fixed disk speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 1.00 | 2.700 | 115.00 | 0.00 | 100 | 0.133 | 0.888 |
| loaded | 1.00 | 3.186 | 161.00 | 8.33 | 82 | 0.097 | 0.797 |
| light | 0.83 | 2.430 | 94.30 | 4.17 | 97 | 0.188 | 0.904 |
| worn | 1.00 | 2.565 | 132.25 | 16.67 | 76 | 0.167 | 0.756 |
| stiff | 1.19 | 3.375 | 150.65 | 12.50 | 91 | 0.099 | 0.858 |

Loaded and worn combine weaker drives with heavier equipment and more dissipative contacts. Light and stiff also change gravity to stress flight timing and joint loading. Each condition changes the servo gains, reflected inertia, paddle friction and contact stiffness. The command delay applies at the motors. The public target remains the issued target.

## Evidence and limits

The [audit](../../scripts/experimental/tt1076_physics_audit.py) uses seed zero and a 50 ms joint pulse ending before impact. All profiles reproduce the same initial ball, arm and paddle state. They diverge under the same pulse. The ball trajectory matches a separate integration of gravity and quadratic drag. Reset reproduces the probe in each world. Tests also check every delayed servo target over 16 solver ticks.

The speed ratios are averages over 32 impact timings for a 2 m/s normal impact on a fixed disk in vacuum with the compiled paddle material. Every tested ratio is below one. Solver timing matters even on the native disk, where the ratio ranges from 0.835 to 0.962. Peak numerical overlap ranges from 5.5 to 6.7 mm across profiles. These are compliant numerical contacts. The test does not establish restitution under spin, oblique strikes or arm motion.

These are synthetic perturbations in one MuJoCo model family. Some balls are outside competition mass and two gravity levels are intentionally artificial. The profiles have no hardware calibration. Camera noise, backlash, changing latency and real grip slip remain untested. Success here would provide evidence of transfer in simulation only.

Run from the repository root with the table-tennis and test dependencies available.

```sh
PYTHONPATH=.:src MUJOCO_GL=egl python -m scripts.experimental.tt1076_physics_audit
PYTHONPATH=.:src MUJOCO_GL=egl python -m pytest -q tests/test_tt1075_held_physics.py
```
