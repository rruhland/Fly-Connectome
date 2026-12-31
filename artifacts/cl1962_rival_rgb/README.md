# CL1962 · Look at the opponent's racket during recovery

At the eighth controller read after beginning to recover, the overhead view gave the correct next side on **104 of 113** separate approaches vs 68 with the same ball history alone. All ten shorter low lateral approaches had the correct sign. The visible racket appears to announce some of the next shot before the opponent makes contact. A long lead is available for choosing a direction. This experiment does not issue new joint movements or measure winning streaks.

[Transfer rule](TRANSFER.md) · [Practice observations](camera-909.json.gz) · [Transfer observations](camera-914.json.gz) · [Replay](../../scripts/continual/rival_rgb_capture.py) · [Readout](../../scripts/continual/rival_rgb_fit.py)

## Source of information

Replay the 48 historical native games with identical events and placements. Add a fixed, steep overhead view above the opponent half in the simulator. On every other global tick between recovery +4 and the next cue, read inclination and rim dimensions from the dark connected silhouette in a 640 × 480 RGB image. No mask from the renderer, decoded request, opponent target, collision, trajectory label or future picture goes into the predictor. It retains the earlier **assisted public ball tracker**. The overhead camera is an extra view absent from the standard player and the physical desk. Its color contrast, pose, lighting and unobstructed view are assumptions.

Fit a standardized ridge map from the last ball reading and arrival features plus observed rim and motion to the later public forecast made at the regular cue. CL909 is practice, leaving out each complete game during scoring. CL914 scores a fixed map from all of CL909. Its matches were used by other studies and give a development comparison. The primary decision is four reads after the saved cut. Delaying RGB by two reads leaves one or two usable frames. A negative control rotates entire image histories between consecutive approaches, including the wrap. All 272 had a usable observation.

| Observation | CL909 sides | CL914 sides | CL914 low | CL914 lateral error |
|---|---:|---:|---:|---:|
| Ball | 115/159 | 68/113 | 6/10 | 172 mm |
| Ball and top view | 150/159 | 104/113 | 10/10 | 71 mm |
| Wrong image history | 95/159 | 65/113 | 6/10 | 269 mm |
| Ball and top view at award | 120/159 | 84/113 | 7/10 | 146 mm |

On CL914 the median lead was 28 reads until the previous legal award and 48 until the first observed inward ball (60 Hz). Height, duration and vertical speed errors were still 85 mm, 55 ms and .671 m/s on average. Using the sign for earlier joint travel while waiting for more precise flight information is more plausible than committing to a full swing from this prediction. An altered posture can cost many previously won shots. Check that cost over every eligible opportunity before any game comparison.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rival_rgb.py) · [Tests](../../tests/test_rival_rgb.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.rival_rgb_capture 909
.venv/bin/python -m scripts.continual.rival_rgb_capture 914
.venv/bin/python -m scripts.continual.rival_rgb_score
.venv/bin/python -m pytest -q tests/test_rival_rgb.py
```
