# CL484 · Stationary racket survey

[Printable A4 pattern](pattern.pdf) · [Source](pattern.svg) · [Plan](PROTOCOL.md) · [File-only check](../../scripts/continual/metric_face.py) · [Simulation](../../scripts/continual/metric_face_score.py) · [Scores](results.json) · [Tests](../../tests/test_transfer_bench.py)

**No motion clearance.** The two views can agree while both are tilted relative to gravity. Independently verify the world frame, wrist registration and blade inclination. If the mount slips, either view is obstructed, or the paper does not sit flat, discard the measurement. See the [physical protocol](../so101_first_drop/REAL_TRIAL.md). The simulation has no measured real camera errors.

## Offline use

After authorization for a stationary check, keep the arm unpowered and supported. Print at actual size on A4 and verify the 100 mm line and distances between opposite dot centers with a ruler. Cut along the dashed circle. Only use a flat face that fully supports it. The paper must be removed before any motion or release. Use registered, rectified 640×480 views of the same eight marks. Keep images, calibration and point files local.

Run `python -m scripts.continual.metric_face /private/path/check.json` from the repository. The JSON object contains three fields.

- `outside` and `wrist` each hold an object with `eye` (three world coordinates in meters), `rotation` (3×3 world-to-camera rotation with rows right, down, forward) and `focal` (square-pixel focal length in pixels). Principal point is (319.5, 239.5). World +z must independently represent up.
- `pixels` contains eight rows in printed order 1 through 8. Each row is [outside u, outside v, wrist u, wrist v]. Start at the upper left of each image, u right, v down. Use the printed IDs even when the pattern appears rotated.

Reject any exception or non-null `issue`. An accepted `normal` points into the upper hemisphere and `from_up_deg` is its angular distance from the supplied vertical. The checker does not access a device, change calibration or provide motor commands. The assumed independent half-pixel measurement error may be optimistic for real markings.

## What the pattern can catch

After [CL483](../cl483_face_check/README.md) fit one rigid pose for the known 100 mm diameter arrangement across both views. Test nine orientations and ten draws each in each simulated rig. Counts show accepted estimates out of 90 per row. Undetected errors can be large.

| Synthetic condition | Center | Changed |
|---|---:|---:|
| 0.5 px marking error | 89 | 90 |
| 1.5 px marking error | 0 | 0 |
| Wrist x rotation 2° | 0 | 0 |
| Wrist y rotation 2° | 0 | 0 |
| Wrist optical axis rotation 2° | 38 | 9 |
| Pattern 3% too small | 0 | 0 |
| Both camera frames and origins rotated 2° together | 89 | 90 |

Clean p95 errors were .312° and .298°. Single-camera drift rejection was 232/270 and 261/270. The first rig missed the 90% threshold. Sixteen of the 47 accepted optical-axis shifts had normal errors above 2°. A shared rotation preserves every reprojection residual. **Keep the independent physical survey.** No real image, lens distortion, occlusion, or tool attachment was evaluated.

Use local [CL466](../cl466_staggered_preflight/README.md) recordings and run `python -m scripts.continual.metric_face_score /path/center /path/changed`. Rebuild the print file using `python -m scripts.continual.face_pattern` with Inkscape. A 254 dpi raster of this PDF measured all four opposite spacings within .001 mm of nominal before printing. Primary, 9.01 CPU seconds for simulation.
