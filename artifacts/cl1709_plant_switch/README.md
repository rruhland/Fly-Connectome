# CL1709 · Carrying one response estimate cost as many hits as it saved

**Continuous updating, reset and fixed each earned 27 powered hits in 24 simulated releases.** Both learning versions earned a first powered lift on 20 drops, compared with 18 fixed, and each gave up two repeat lifts. The extra first lifts did not occur on the first drop of any setup.

[Protocol](PROTOCOL.md) · [Run](../../scripts/continual/plant_switch.py) · [Simulated actuator](../../scripts/continual/plant_switch.cjs) · [Audit](../../scripts/continual/plant_switch_score.py) · [Results](results.json) · [Memory comparison](../cl1715_routed_play/README.md)

The arm's resting gain stays fixed. Each setup has two responses with different delays and shapes, restored after an unannounced change. Replace the transient after ten idle reads while the nine most recent pitch increments are zero. No joint position or command history is reset. Use 30 Hz commands and a two-camera simulation with every movement feeding the next exposure and contact. The slower response starts in setups 1 and 2. Each two-drop phase includes .62 and .78, with order crossed against initial speed. These synthetic bodies have no measured probability on the user's arm.

The online player updates through and across drops. Reset starts from the table estimate on every drop and learns within the drop. Fixed keeps the original pitch response estimate. All retain the previously practiced bounce controller, feedback, camera processing, release and stopping rules. Count consecutive contacts from physical hit two before expiry, above 50 mm/s upward and at least 45 mm rise.

| Estimate | Hits | ≥50 mm | Initial / changed / restored | Reached one / two | Full rapid turns measured / issued |
|---|---:|---:|---:|---:|---:|
| Online | 27 | 27 | 10 / 10 / 7 | 20 / 7 | 18 / 17 |
| Reset | 27 | 26 | 9 / 10 / 8 | 20 / 7 | 18 / 17 |
| Fixed | 27 | 27 | 10 / 10 / 7 | 18 / 9 | 21 / 22 |

Median one, no triples. First drops 1 / 0 / 1 / 2 in all conditions. No activation on twelve holds. Relative to fixed, online gained on 170911 and 170912 and lost second lifts on 170902 and 170904. Relative to reset, online gained on 170911 and 170930 but lost on 170904 and 170915. Comparisons include downstream changes in preparation, images and movement.

On shared intervals online and fixed median measured speeds were 19.94 and 19.27°/s, jerk per speed 431 and 447 s⁻². The three-read movement on 170910 expired before appreciable measured velocity. The first summary failed on its undefined statistics. Omit it for all speed and jerk medians only, retain its score and reversals. Median travel in the following 500 ms was .594 vs .387°, peak 3.12 vs 3.37°. The reversal difference alone does not establish better settling.

All 6,300 camera reads reissued from recorded detections. All 12,192 actuator receipts matched, including preparation. The public motor audit separately checked each rate. CPU 525.67 s including verification, plus about 82 s for the earlier verification before the summary fix.

## Reproduce

Use a clean output directory containing the protocol and keep the committed input studies, Node, OpenCV, EGL and the public real-bouncing Git object available. From the repository root run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for g in 0 1 2 3; do
  for mode in prior reset fixed; do
    .venv/bin/python -m scripts.continual.plant_switch "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.plant_switch_score "$g"
done
.venv/bin/python -m scripts.continual.plant_switch_score
```

Elapsed CPU fields change downstream hashes. Use the committed inputs when checking individual stages.
