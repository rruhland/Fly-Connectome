# CL841 · A moving lens can look like a flexible racket

[Protocol](PROTOCOL.md) · [Rendering](../../scripts/continual/wrist_rebound.py) · [Timestamped ellipse measurements](frames.json.gz) · [Estimator](../../scripts/continual/wrist_rebound_score.py) · [Results](results.json) · [Checks](../../tests/test_wrist_rebound.py)

**The external image and encoder history separated the simulated effects during the move into Ready. Wrist motion alone was ambiguous.** The gripper lens saw movement on all 12 tilted starts with a rigid blade and a moving mount. No rigid blade passed the external filter comparison. All 12 tilted flexible starts passed it, including the case with the camera mount movement disabled. [CL842](../cl842_preparation_memory/README.md) tests the effect of using this information in play.

## Isolated switches

Reuse the 24 CL834 visual adjustments including those before six waits. Keep each actual actuator history, timing profile, scene and grip. Apply the CL798 grip rotation to the blade, undo it on the gripper lens, and independently switch blade deflection and wrist mount deflection on and off. Use the same CL834 oscillator and observed commands in all versions. The two deflections share a driving signal. The simulator does not model loosely attached cables, a slipping joint or an independently resonating camera. Test separately in combination before inferring physical behavior.

For each camera use eight pre-movement images and 29 during the one-second empty preparation, separate seeded sampling phases and ±1 ms delivery jitter. Render 640 × 480 raw exposures with simulated blur and MJPG orientation, no ball or fingers. Only host times, noisy black-face ellipse measurements and encoder increments are available to the estimators. This is **extra simulated observation during the existing motion**, not an extra command or a first-drop outcome. The scene lacks a moving housing and the wrist background is static. Public Desk 65 records cannot validate this estimate.

| Positive for relative movement or deflection | Rigid, fixed lens | Rigid, moving lens | Flexible, fixed lens | Flexible, moving lens |
|---|---:|---:|---:|---:|
| Wrist ellipse change | 0 / 0 / 0 | 12 / 3 / 6 | 12 / 3 / 6 | 12 / 3 / 6 |
| External residual above threshold | 0 / 0 / 0 | 0 / 0 / 0 | 8 / 0 / 4 | 8 / 0 / 4 |
| External improvement over rigid fit | 0 / 0 / 0 | 0 / 0 / 0 | 12 / 0 / 6 | 12 / 0 / 6 |
| Wrist and external improvement | 0 / 0 / 0 | 0 / 0 / 0 | 12 / 0 / 6 | 12 / 0 / 6 |

Entries are **tilted / level / held-wait preparations** out of 12 / 6 / 6. None lacked sufficient detections. All six level grips go unrecognized by the external test, three with no command change at all. Treat silence as missing information. The two-camera test gave no advantage over the external comparison here. Each set of external images is deliberately identical across the two camera-mount conditions. The 96 assignments are repeated measures on 24 preparations.

## Evidence used

The wrist score is the RMS change in the ellipse center and both radii relative to stationary medians. The external estimate converts vertical image motion into approximate millimeters from the supplied 76 mm radius. Reconstruct nominal vertical motion from the known Ready levers and quantized pitch encoders. Fit a free offset, a scale between .75 and 1.25 and image age between 20 and 85 ms for each displacement hypothesis. Compare an encoder-only prediction to the four [CL758 filters](../cl758_table_tool/README.md) learned from table motions reissued on other simulated desk assemblies. Require reduction in mean squared residual of at least .10 mm². The smallest positive on tilted flexible starts was only .102 mm². The greatest reduction on rigid starts was .0034 mm². No missed case was removed from these denominators. The assumptions favor a distinct relationship for each source. This is an assisted simulation result on one family of deflections.

Run with CL829 settings and CL834 archives. About 91.38 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.wrist_rebound
python -m scripts.continual.wrist_rebound_score
python -m pytest -q tests/test_wrist_rebound.py
```
