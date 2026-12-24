# CL955 · Swapping the motors changed frozen play far more than adapting play

[Protocol](PROTOCOL.md) · [Motor intervention and replay](../../scripts/continual/drive_cross.py) · [Results](results.json)

Switch only the simulated response curves assigned to shoulder and elbow in CL952. Hold the camera timing and tilt estimate at the original values. The resulting encoder path during leveling changed. Recompute the expected encoder counts independently under the switched assignment, then check that the issued preparation commands are identical to the archive.

| Active strikes in eight seconds | Standard online / frozen | Exchanged online / frozen |
|---|---:|---:|
| 86402 | 24 / 8 | 23 / 8 |
| 86406 | 5 / 4 | 5 / 20 |
| 86410 | 8 / 8 | 9 / 21 |
| Five others | 6 / 5 | 6 / 4 |

Across both assignments the difference in online advantage was +28 for standard. Removing one room at a time left +27, +13, +28 and +16. It split +1 and +27 by original room condition. Across all eight releases the sum of absolute online changes was two strikes. The largest effect was how well a frozen estimate happened to work. The additional joint forecast accuracy does not establish a better control goal.

On the newly switched runs online made 43 active strikes, four runs through fourth and 19 near target vs 26, three and four frozen. Both reached five pairs and missed 86407. No early or held play. One online run remained open. Joint prediction error on the same commands was .060° vs .132°. Reversals were 17.50 vs 17.06 per moving second and jerk per speed 690 vs 629. Replayed public inputs, issued commands, posterior fits, movement limits, stops and impact histories with the CL864 verifier.

Development cases with assisted preparation. The tool and actuator experiments use separate changes to the same baseline, leaving the joint intervention untested on the opposite tool. Recorded Python CPU 177.81 s excluding Node and an initial abort when the original encoder path differed.

```sh
python -m scripts.continual.native_batch drive_cross 0 1 2 3
python -m scripts.continual.drive_cross score
```
