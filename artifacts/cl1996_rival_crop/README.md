# CL1996 · A fixed 192 × 192 overhead view of the opposing racket

[Camera protocol](PROTOCOL.md) · [Game protocol](APPLICATION.md) ·
[Summary](summary.json) · [Lens](../../scripts/continual/rival_crop.py) ·
[Reusable adapter](../../scripts/continual/rival_crop_optin.py) ·
[Tests](../../tests/test_rival_crop.py) · [Checksums](files.sha256)

The smaller view preserved the predicted side on **113 of 113** transfer
approaches, including all nine existing errors. Sensor p95 elapsed time
fell from **72.13 to 21.44 ms**. One observation fell outside the window
and one lateral forecast changed by 418 mm. Keep the adapter optional.

## Measurement

The first two early readings per recovery in CL909 practice placed the
opposing rim centers at x 275–361 and y 44.6–143.9 in a 640 × 480 image.
Render a fixed 192 × 192 view at columns 224–415, rows 0–191. A smaller
framebuffer and a restricted camera frustum preserve the angular pixel
scale, pose, lighting and 4× multisampling. RGB intensity thresholds and
the least-squares fit to the rim follow [CL1962](../cl1962_rival_rgb/README.md).
The only returned information is a seven-field silhouette observation in
the original image coordinates or a missing reading. Reject ambiguous or
edge-clipped candidates. The detector receives RGB alone. The position
of the window never follows a hidden state or a future reading.

The [matched native replay](../../scripts/continual/rival_crop_native.py)
uses every scheduled exposure, alternating camera order at the same
simulated instant. It verifies the signed controls' native proof against
CL1962 and checks each archived full-camera measurement against its new
reading. A [transfer restart](TERMINAL.md) retained two previously
unarchived exposures on a last recovery that had no subsequent request.
The [offline comparison](../../scripts/continual/rival_crop_score.py)
uses the original public ball history and fits the original ridge from
full-camera CL909 records. Each practice forecast excludes its whole game.
Transfer freezes the practice map. Every trial keeps its original later
public forecast as target. The early side is the sign of predicted lateral
arrival. This retains the assisted public tracker and an extra overhead
view, both assumptions of the earlier studies. No change to a standard
player, launcher, practice data or protected campaign.

## Results

The pilot repeats the first four practice games. The two larger sets
cover 48 distinct archived games. Timing counts every exposure including
first use, slow frames and the unmatched reading. The columns below give
milliseconds per render and detection combined.

| Panel and sensor | Wall p50 | Wall p95 | Wall max | CPU p50 | CPU p95 | Valid by 33.33 ms |
|---|---:|---:|---:|---:|---:|---:|
| [Pilot](pilot-msaa-score.json) full | 58.78 | 63.81 | 88.01 | 58.74 | 62.35 | 0/34 |
| Pilot window | 18.11 | 19.61 | 49.03 | 17.98 | 19.61 | 33/34 |
| [Practice](practice-msaa-score.json) full | 54.16 | 77.15 | 203.23 | 54.13 | 71.81 | 0/318 |
| Practice window | 16.35 | 19.92 | 71.30 | 16.34 | 19.84 | 314/318 |
| [Transfer](transfer-msaa-score.json) full | 62.27 | 72.13 | 98.06 | 62.08 | 65.98 | 0/228 |
| Transfer window | 19.29 | 21.44 | 46.38 | 19.25 | 20.29 | 223/228 |

Elapsed p95 ratios were 3.25×, 3.87× and 3.36×. All three met the original
gates. The optional second pass without multisampling was unnecessary.
Transfer p95 render alone took 68.29 vs 20.70 ms elapsed and 63.21 vs
19.61 ms CPU. Detection p95 elapsed took 3.03 vs .79 ms. These percentiles
are measured separately and do not add. The first window render and
detection took 49.03, 38.27 and 46.38 ms. Only 77/228 transfer requests
finished within a single 60 Hz read.

All 318 practice silhouettes and 227/228 transfer silhouettes matched
exactly in all seven fields. Pixel identity failed on every frame. The
practice images differed from the corresponding full windows at 343 of
11,722,752 pixels with peak channel difference 34. Transfer images differed
at 249 of 8,404,992 pixels by at most one level. On transfer game 14,
tick 732, the full detector reported x 125.5 outside the window. The
small view reported missing. The earlier sample remained available.
Lateral forecast changed by .418 m, even though the predicted sign did
not. Raw RGB is not interchangeable and the higher-level observation
can differ.

Fixed simulated delivery two reads after capture preserved 15/17 pilot,
150/159 practice and 104/113 transfer sides, including all 10 low
transfer sides. Lateral transfer mean absolute error changed from 71.2
to 68.2 mm. In a separate sensitivity calculation, discard readings
whose measured elapsed service time exceeded two reads at 60 Hz. The
window then retained 15, 149 and 104 correct sides, with one missing
practice prediction. The full camera had no eligible frames. A real
controller would need the ordinary fallback when both frames are absent.
This calculation omits scheduling, queuing, ball tracking, joint control
and inference. Simulated delay in play is fixed. Meeting the per-exposure
deadline here does not imply closed-loop real-time performance.

The [pilot](pilot-msaa.json), [practice](practice-msaa.json) and
[transfer](transfer-msaa.json) workers ran sequentially on CPU 2 with
other host work on a shared four-core quota. Load averages and throttling
are archived. No other process pinned solely to this core registered
CPU time in the start/end snapshots. These can miss transient processes
or work with broader affinity. In transfer, court and camera setup took
5.40 elapsed seconds after imports and data loading. Matched native replay
took 167.22 elapsed seconds including both renderers and logging checks.
Remaining time outside paired captures was 149.55 seconds. Total paired
camera CPU cost was 13.32 s full and 4.08 s window.

## Complete games

The [adapter trial](games/play.json) played the first four archived CL1979
high starts in order, from empty memory with the controller retaining its
updates. At the original two-read simulated delay, all four transcripts
matched after removing timing fields, with separate camera source pins.
The scores were 2, 2, 10 and 16. Every one of 3,661 controls and 60
camera samples matched. A fresh [CL1970 witness](games/witness.json) used
the unchanged full camera, rechecked the six points and reproduced every
published proof. Four matched games do not establish parity on new inputs.

Saved simulation workers consumed 575.07 CPU seconds including compiler
children. The complete game worker used 78.37 and the independent witness
61.87 seconds. This total excludes offline scoring, reporting, tests,
inspections and the stopped first transfer run whose last printed subtotal
was 34.05 seconds. All 22 tests passed.

## Python API

To opt in for new serial, isolated experiments, install the context before
creating the original CL1962 camera. The context changes both the lens and
the detector for one interpreter until exit. Do not overlap another court
or nested sensor in that interpreter. Keep the base source pins and add
the two camera files to your input manifest.

```python
from scripts.continual import rival_crop_optin

files.update(rival_crop_optin.sources())
with rival_crop_optin.enabled():
    run_serial_court()
```

An explicit camera consumer may instead use
`with rival_crop.lens(arena) as capture` and call
`rival_crop.inclination(capture())` at each scheduled read. Provide the same
two-read simulated delay and treat missing readings as unavailable. The
adapter delegates gating and fallback to the existing player. It has no
wall-clock scheduler. The camera assumes the reviewed MuJoCo 3.17.0 EGL
framebuffer schema and a static sideline and backdrop. Occlusion, changes
in color or illumination, a moved camera, another opponent or wider
racket travel could invalidate it. Retain an independent full-view check
for further experiments. This does not establish an improvement in play,
real-time robot control or a deployable physical sensor.

## Reproduction

Use the [earlier environment](../cl1725_preparation_effect/README.md)
from the repository root. To validate the supplied outputs, set the
environment below and run the report, tests and checksum commands.
To regenerate them, use a separate checkout retaining the two protocols
and sources with generated CL1996 JSON files and the game directory
absent. Timing changes from run to run. The report recomputes the scores
from each exposure log, including the original practice and transfer
forecasts. The checksum list covers the archived run.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for stage in pilot practice transfer
do
    taskset -c 2 .venv/bin/python -m scripts.continual.rival_crop_native "$stage"
    taskset -c 2 .venv/bin/python -m scripts.continual.rival_crop_score "$stage-msaa"
done
taskset -c 2 .venv/bin/python -m scripts.continual.rival_crop_games play
taskset -c 2 .venv/bin/python -m scripts.continual.rival_crop_games verify
taskset -c 2 .venv/bin/python -m scripts.continual.rival_crop_report
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rival_crop.py
taskset -c 2 sha256sum --check --quiet artifacts/cl1996_rival_crop/files.sha256
```
