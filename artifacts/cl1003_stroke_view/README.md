# CL1003 · Earlier table movements sometimes reveal a new attachment

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/stroke_view.cjs) · [Estimator and scoring](../../scripts/continual/stroke_view.py) · [Results](results.json)

Two movements reduced mean absolute error from 1.72° with a single static view to 1.01°. Five errors exceeded 2°. Keep the public observations for learning which movements are informative. The accuracy screen failed.

| Available measurements | Mean error | Within 1° / 24 | Above 2° | Worst |
|---|---:|---:|---:|---:|
| Assume level | 1.77° | 8 | 13 | 2.99° |
| Stationary | 1.72° | 7 | 12 | 3.63° |
| First displacement | 1.45° | 10 | 9 | 3.64° |
| Second displacement from rest | 1.15° | 15 | 6 | 2.90° |
| Both | 1.01° | 14 | 5 | 2.53° |
| Both with another movement's encoders | 3.34° | 5 | 18 | 5.99° |

Reduce pairs of CL636 table movements to the desk range, limiting each reference change to two encoder counts. Use the initial resting view and a hold after each stroke. All 72 sets of five rendered side images supplied enough observations. Median preparation 3.80 s, measured joint path 19.49°. Physical responses include the simulated disturbance and blade compliance. This evaluates reuse of simulated prior movements, with no score for returning a table shot.

Use quantized encoders with the existing nominal arm map to condition an analytical pinhole model. Simulate 8,192 random lens, attachment and pose perturbations per set of measured poses. Fit a quadratic ridge readout relating appearance changes in the initial face frame to apparent grip error, as in [CL897](../cl897_disk_practice/README.md). Synthetic training supplies geometry labels. The observer gets no test camera or tool calibration. The nominal kinematic map also participates in rendering, which can make the result optimistic on a physical body. The fit assumes the starting pose, a level base, the appearance of the disk and a stationary side camera during both motions.

Mean error .88° on shifted cameras and 1.15° on wider departures. Many pairs moved the disk in nearly the same direction. [CL1004](../cl1004_motion_axes/README.md) trains movement directions from the archived encoder and image differences here.

Use CL998 dependencies and run `python -m scripts.continual.stroke_view`. Recorded Python CPU 15.95 s excluding Node.
