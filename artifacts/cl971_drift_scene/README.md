# CL971 · Transfer between views required checking how the camera moved

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/drift_scene.py) · [Results](results.json) · [Tests](../../tests/test_drift_scene.py)

**A single visual offset performed worse than assuming level after camera changes.** Estimating the image rotation from background features and correcting saved offsets brought the mean error on 20 such views from 5.94° to .45°. Combining those predictions with [CL805](../cl805_scene_vertical/README.md)'s gravity estimates gave .42° vs .60° from gravity alone. This is a prediction test on the same 40 recorded simulated offers. The controller did not use the new predictions.

| Estimator | Mean absolute error on 32 familiar views | Within 1° | Error on 20 camera changes | Within 1° |
|---|---:|---:|---:|---:|
| Level | 1.72° | 10 | 1.88° | 5 |
| Single pooled reference | 5.38° | 4 | 5.94° | 0 |
| Reverse estimated camera rotation | 8.88° | 10 | 11.78° | 2 |
| Earliest matching offset | .43° | 31 | .46° | 19 |
| Registered mean, raw drift | .40° | 29 | .34° | 19 |
| Registered mean, corrected drift | .43° | 30 | .45° | 18 |
| Gravity memory | .56° | 27 | .60° | 16 |
| Equal blend with gravity | .42° | 31 | .42° | 19 |

On all four immediate returns to a previous room, the combined error averaged .40° and all were within 1°. There were predictions on 30 of 32 familiar views and no registered matches on eight novel-room visits. Missing predictions are scored as zero adjustment. First visits averaged 1.88° error under that fallback. Neither registration nor remembering a room solves the initial alignment problem for an unknown camera. A simpler raw signal beat the combination on mean error in this panel. Avoid treating every component as necessary.

Learn [CL970](../cl970_relative_grip/README.md)'s offset from the difference between inferred grip error and the neutral blade angle seen before the drop. Associate each offset with the static background above the racket. Use CL805's mutual ORB matches and robust image transform checks. For each accepted match, subtract estimated image rotation from the old offset before averaging with other matches and adding the present blade angle. The gravity comparison estimates a vertical direction from earlier rebound curvature. The combined estimator averages available outputs. Use only earlier records. No updates from four held descents.

Run `python -m scripts.continual.drift_scene` in the CL805 environment. Verify all saved input digests, rendered empty blade measurements and historical gravity forecasts. 10.50 Python CPU seconds. No physical camera or motion validation.
