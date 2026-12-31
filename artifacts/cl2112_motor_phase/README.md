# CL2112 · Anticipate the arm's motion before issuing the next command

**The real movements supported rapid learning. Earlier simulated table tennis did not beat learning from scratch.** The question was how much motion to expect in the next two camera intervals before seeing even the next joint request. This differs from replaying the consequences of known future inputs. No changed action, new hardware data or claim of better physical bouncing.

Fit [three readouts](prior.json) to 16,405 completed intervals in 28 simulated table points. Associate timestamped reference and encoder displacements with three damped sine/cosine pairs, along with current displacement, tracking gap and measured speed. Recursive least squares updates the prediction on each completed interval. Reset recent traces and pending windows at each new encounter. The actor does not receive the task label. The fixed, updating, and reset-to-prior forecasts can also compete using the errors they have already made. See the [protocol](PROTOCOL.md) for the oscillator and rapid motor adaptation references.

### Predicting the public arm recordings

The 18 previously reviewed Desk 65 movement records yielded 377 complete forecasts on three pitch axes. Mean absolute error in encoder counts per nominal 30 Hz tick. The sample used to teach a prediction always came later. The first attempt had only 20 predictions. The final eight had 189 predictions and 47 individual-axis reversals, requiring initial and subsequent speeds over half a count per tick in opposite directions.

| Model | First | All | Last eight | Last eight reversals |
|---|---:|---:|---:|---:|
| Continue current speed | 1.622 | 1.809 | 1.688 | 3.62 |
| Fixed table prior | 1.248 | 1.232 | 1.182 | 1.75 |
| Reset to prior each attempt | 1.339 | 1.190 | 1.126 | 1.78 |
| Use only immediate features, update | 1.277 | .982 | .942 | 1.47 |
| Equal-width delay line, update | 1.355 | .907 | .819 | 1.17 |
| Rotate prior axes, update | 1.184 | .851 | .774 | 1.01 |
| Blend fixed, carry and reset | 1.296 | .929 | .844 | 1.18 |
| Rotary history, warm updating | 1.339 | .850 | .766 | 1.00 |
| Rotary history, cold updating | 1.363 | .833 | .749 | .96 |

Keeping motion memory helped. Retaining the meaning of the table-trained axes did little. A modest first-attempt lead vs cold also appeared with an intentionally misplaced prior. The alternative arbitration spent 66% of its weight on updating in the final eight. No promotion for that gate or a specific table prior.

### Return to table play

Forecasted the same 32,549 intervals in [CL2100](../cl2100_rally_random/README.md) with or without the physical records between table histories. Errors were higher in these faster movements. Updating the rotary history gave 7.348 vs 7.360 with desk skipped, 8.248 vs 8.576 on the first point. Errors in changing directions remained substantial at 16.57. The comparison establishes predictive retention on recorded movements. The same commands were replayed in both histories, so it cannot establish retention of active play.

All blended predictions and weights matched the independent chronological implementation. Arrays in [traces.npz](traces.npz) include predictions made before future observation and the resulting labels. The last axis is shoulder, elbow and wrist pitch. Read model order from the summary. 23.72 CPU seconds.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/motor_phase112.py) · [Tests](../../tests/test_motor_phase112.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.motor_phase112_score fit
taskset -c 0 .venv/bin/python -m scripts.continual.motor_phase112_score score
.venv/bin/python -m pytest -q tests/test_motor_phase112.py
```
