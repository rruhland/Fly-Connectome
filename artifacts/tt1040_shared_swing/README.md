# TT1040 · Reusing one arm movement across nearby flights

The screen agreed with TT951 on **317 of 320** practice labels. All 159 predicted wins paid in TT951. Three real wins were screened out. On the mutually successful shots the largest departure velocity discrepancy was 5.9e-12 m/s. The 53 unusual TT969 prior movements and 11 TT1036 repairs were already available. These are historical practice comparisons. They establish neither policy transfer nor game scores.

The screen generated 5,184 labels in 0.666 CPU seconds on one core, with 2,218 estimated wins. The full teacher took 2.433 CPU seconds for 320 labels. The resulting **59.2-fold per-label speedup** compares 81 horizontal shifts per swing with five separately graded offsets per swing. The number of independent incoming examples stays at 53. The screen is useful when training on many small variations of each movement. For a single flight use TT951. Measurements exclude prefix acquisition, Python imports, compilation and world setup.

## Geometry and approximations

Apply a constant horizontal translation to the incoming ball at cue +6. Free-flight aerodynamics are invariant to that translation. The same holds for a bounce on the interior of the flat table. This works even on the few cuts just before the bounce. Restrict use to arrivals far enough from the edge for the shifted bounce to remain on the panel. The synthetic flight may have no matching history under the reactive partner.

In a private MuJoCo copy, shift the ball laterally clear of the arm. At each physics step check the candidate ball locations against the cylinder pose. Fork the full state for each possible first contact, restore its candidate ball position and run coupled MuJoCo until separation under TT951 feedback. Estimate subsequent free flight with drag, gravity and spin. This skips played net cords, some edge bounces, later velocity and CAD checks, second touches and possible other collisions. Use the full teacher to validate chosen demonstrations. The screen cannot certify a legal or safe movement.

Only x and y translation in metres is supported. Apply the same offset to the first two camera channels as a synthetic input if needed. That approximation has no new stereo render or tracker. Use only public camera and body data in a player. Keep the targets, native snapshot, intervention and grading inside practice.

## Reuse

Launch from the repository root with `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one BLAS and OpenMP thread including `OMP_THREAD_LIMIT=1`. Create one world in a process and use the assigned CPU instead of 4 if necessary.

```python
import numpy as np
from scripts.experimental import tt1040_shared_swing as X

a = X.F._world(4)
cuts = X.F._tt991_cuts()
drives = X.anchors()  # each block starts with prior, then any TT1036 repair
xy = X.grid()         # ±60 mm, 15 mm steps, zero at 40
X.compiled()
with np.load(X.F.F.TEST) as bank:
    public = bank['public']  # 53 x 7 x 18, through +6 inclusive
with X.F.H.U.Y.course(a), X.F.H.S.C.NEAR.local.partner.enabled([]):
    env = X.F._env(a)
    for cut, D in zip(cuts, drives, strict=True):
        cut.restore(a)
        screen = X.measure(env, cut.args, D, xy)
        official = X.reference(env, cut.args, D, xy[40])['legal']
```

Supply a finite array of feedback drives shaped (n, 32, 5) and translations shaped (k, 2). The screen returns (n, k, 7) with estimated win, first impact microstep starting at 1, three departure velocities and approximate landing x and y. Unobserved fields are zero. Offsets beyond 120 mm raise an error. The audit covers offsets through 60 mm. Each call reads the restored root without advancing it. Restore once per new cut. The full reference accepts a single offset and returns the TT1035 practice measurements.

Run `.venv/bin/python -m scripts.experimental.tt1040_shared_swing run` to repeat the pinned audit. See [protocol](protocol.json), [results](summary.json), [paired records](audit.npz) and the [wrapper](../../scripts/experimental/tt1040_shared_swing.py).

## Evidence and related work

[TT1041](../tt1041_movement_yield/README.md) measures additional distinct movements and CPU cost including full checks. [TT1042](../tt1042_rendered_shifts/README.md) tests the separate synthetic camera approximation using newly rendered stereo.

[MimicGen](https://github.com/NVlabs/mimicgen) demonstrates the value of collecting variation around a small demonstration set. Here the useful decomposition is physical. The driven arm and incoming ball evolve independently until contact. The [competitive robot table tennis dataset](https://github.com/google-deepmind/competitive_robot_table_tennis) also distinguishes 13,088 rally releases from 2,704 serves. Both are useful design precedents. No external data or implementation was incorporated into this experiment.
