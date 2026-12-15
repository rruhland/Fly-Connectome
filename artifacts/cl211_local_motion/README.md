# CL211 · Local motion learning improved face prediction

[Protocol](PROTOCOL.md) · [Local estimator](../../scripts/continual/local_motion.py) · [Comparison](../../scripts/continual/local_motion_score.py) · [Results](results.json)

Use the same 64 earlier movements and forks as CL206. Each output joint has its own distance measure, emphasizing the current tracking error, preceding movement, command and whether the error is large enough to saturate the response. At each step fit a regularized linear model from up to 64 nearby observations. The use of local regressions draws on the [open-source LWPR implementation](https://github.com/ipab-slmc/lwpr/blob/master/src/lwpr_aux.c). This code uses fixed features, local least squares and a nearest-neighbor tree. There is no projection learning or backpropagation.

| Mean error at measured contacts | Zero change | Nearest | Global same features | CL203 | Local |
|---|---:|---:|---:|---:|---:|
| CL176 center, mm | 11.30 | 8.27 | 5.08 | 4.98 | 4.44 |
| CL205 center, mm | 16.37 | 16.77 | 11.88 | 15.70 | 11.91 |
| CL176 face normal | .00888 | .00867 | .00547 | .00406 | .00372 |
| CL205 face normal | .03797 | .03861 | .02741 | .03101 | .02498 |
| CL176 center velocity, m/s | .143 | .197 | .260 | .177 | .134 |
| CL205 center velocity, m/s | .127 | .196 | .191 | .176 | .117 |

The pulse AUC was .909 compared with .896 for CL203. Holding the encounter times common between movements yielded face errors of .00484 and .02659. Only the face met all component tests. The center barely lost to the global comparison on CL205. Speed still improved less than 20% over zero. Predicted face direction does not guarantee aim or legal credit. [CL212](../cl212_opening_angle/README.md) tests control on openings.

Local forecasts took 1.53 CPU seconds vs .04 global over the complete batched diagnostic, with lookup building included. No per-tick live latency demonstrated. CPU 2.22 seconds after initial checks. Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.local_motion_score`.
