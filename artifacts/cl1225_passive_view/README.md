# CL1225 · Measure an apparent rebound using one saved view

[First sample](side-0.mp4) · [Second sample](side-1.mp4) · [Setup guide](../../docs/reconstruction/BOUNCE_CHECKS.md#check-a-saved-stationary-paddle-clip) · [Tool](../../scripts/continual/passive_view.py) · [Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/passive_view_score.py) · [Results](results.json) · [Tests](../../tests/test_passive_view.py)

A local review for a stationary paddle, one fixed external camera and a held orange ball. No joint or optical logs needed. Reports a vertical rebound proxy, its predicted and observed peak heights and the frames to inspect manually. No new movement, hardware or controller integration. The two samples are **simulated** 640 × 480 clips. In the second, the earlier observation predicted a peak 3.63 ball radii above the estimated contact height. The initial model gave 5.21. The observed value was 3.68.

```sh
python -m scripts.continual.passive_view artifacts/cl1225_passive_view/side-0.mp4 artifacts/cl1225_passive_view/side-1.mp4
```

Use a five-frame stationary reference and track the descent, low, rebound and first visible peak from raw side frames. The estimated contact position is 1.3 held radii above the apparent face center. The square root of peak height divided by drop height approximates the vertical speed ratio when gravity is constant, the paddle is still and the projected scale changes little. Spin, perspective, impact deflection and paddle motion can bias it. The parallel predictors use the population value .659, the last observed squared ratio and the average of all earlier squared ratios. A failed estimate leaves the history alone. All predictions are made from the held frames before looking at the flight.

## Controlled comparison

Twelve rendered views varied distance, roll, tilt, focal length, shutter duration and cadence at 25–40 fps. Stationary angled blades, gravity, oblique impact, variable release position, simulated exposure and JPEG noise. All 48 releases gave estimates with median absolute error .020 and worst .036 against simulated outgoing / incoming vertical speed. None of 12 held clips or 12 off-paddle misses gave an estimate. The simulation omits real deformation, spin and accidental movement. The controlled camera set is easier than [the full detector histories](../cl1226_passive_challenge/README.md), which miss the coverage target.

| Peak error in held radii | Count | Initial | Most recent | Pooled |
|---|---:|---:|---:|---:|
| First encounter | 12 | 1.00 | 1.00 | 1.00 |
| Later, same setup and ball | 18 | 1.03 | .07 | .06 |
| First unseen change | 6 | 1.06 | 1.83 | 1.81 |
| One observation after change | 6 | 1.04 | .03 | 1.21 |

These are mean absolute errors. The three later rows select three subsequent drops per fixed view and the last two drops per changing view. On changing views the second pre-change drop is omitted from the table and still informs learning. A familiar setup makes the pooled prediction useful. An invisible switch makes that same history stale. Future tests should separate camera geometry from rapidly changing ball response. The ratio alone cannot identify the cause or establish a physical limit.

Reproduce the study with `python -m scripts.continual.passive_view_score` and FFmpeg with libx264 to write the examples. The local review needs NumPy and OpenCV only. Python CPU 34.49 s for the successful study, excluding FFmpeg. An earlier serialization attempt failed and the samples were re-encoded for playback.
