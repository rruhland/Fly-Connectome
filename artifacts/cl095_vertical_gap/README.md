# CL095 · Ball height and blade height at a common depth

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/vertical_gap.py) · [Measurements and scores](results.json)

**Two better optical forecasts qualified for a motor test. The continuing updates did not beat frozen calibration by the required margin.** All errors below are absolute vertical differences in mm at y = −1.53 m. The first four columns give means. #13 in CL089 is the anomaly we identified before testing.

| Forecast | CL087 (23) | CL088 (19) | All | Without #13 | Median (all) |
|---|---:|---:|---:|---:|---:|
| TT1730 single |39.71|38.57|39.19|32.19|25.70|
| Three-frame median |28.12|24.65|26.55|26.83|23.73|
| Fixed drag |37.38|38.50|37.88|28.93|22.17|
| CL019 after 41 earlier observations, updated |27.47|19.40|23.82|15.75|8.69|
| Frozen after 41 |25.10|23.16|24.22|18.32|10.86|
| Cold updates |36.07|22.61|29.98|22.04|14.59|
| Earlier 41 then wins |29.94|28.81|29.43|21.50|13.09|
| Earlier 41 then faults |26.66|15.43|21.58|14.33|11.71|

The residual model learns the discrepancy between a fixed drag prediction and a later observed crossing by recursive least squares. It starts anew at this depth. Use 41 earlier CL048 and CL064 inputs, then predict before each new update. The outcome subsets use historical TT2051 awards. Neither the model nor the selection of examples gets access to simulator state. Forecast triples in the archive use x, z and four times elapsed seconds. Error summaries use millimetres and milliseconds. Online timing error averaged 2.98 ms against 15.50 single and 17.37 median. Lateral error grew from 3.71 to 4.69 mm. On #13 the last three vertical speeds were about −3.03, −3.17 and −1.97 m/s. The median cut a 326 mm underestimate to 15 mm. Carry still underestimated by 355 mm.

**Independent diagnostic.** Each evaluation flight was replayed from recorded table separation. The last pre-approach ball positions matched within 1e−8 m. All crossings preceded approach. Mean difference between the public and native crossing was 0.57 mm vertically. Mean native forecast error was 39.03 single, 26.38 median and 23.69 online. These tracks are simulated estimates from the two external cameras.

| Outcome | Count | Ball forecast | Prediction minus reference | Reference timing change | Reference minus encoder | Gap | Same sign at approach |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean miss |13|26|141|23|121|133|13|
| Contact |28|26|82|19|98|41|24|
| Fixture |1|7|204|10|150|71|1|

The five height columns are medians of absolute values in mm. The signed terms in each record add to ball minus paddle height. First use the original forecast time for the joint reference, then move it to the observed crossing time, then substitute encoders. Both joint sequences use TT1065 with CL055 camera registration, leaving some uncertainty from the changed grip length. The terms often cancel. Reference angles lead moving joints by design, and this plane precedes impact. Treating the whole reference difference as a correctable motor error would be misleading. No policy was changed. Cost about five CPU seconds including native replay, excluding imports before the timer.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.vertical_gap
.venv/bin/python -m pytest -q tests/test_vertical_gap.py
```

**Later calibration audit.** One training example crossed the reference plane just after racket contact. No practice example received forecast credit. All evaluation samples preceded approach. Omitting the affected training example diagnostically changed online mean absolute error from 23.82 to 23.90 mm. See [CL097](../cl097_blade_credit/README.md).
