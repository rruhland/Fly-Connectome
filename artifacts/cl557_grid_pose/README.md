# CL557 · Independent, stationary paddle plane check

[Printable A4 target](paddle-plane.pdf) · [True-size SVG](dots.svg) · [Read-only tool](../../scripts/continual/grid_pose.py) · [Experiment](../../scripts/continual/grid_pose_score.py) · [Plan](PROTOCOL.md) · [Results](results.json)

This is a simulation-tested diagnostic for an independently registered fixed camera. It has no motor interface. It cannot authorize a powered drop. The tool estimates the normal of a known flat target, which can differ from the actual blade if the target curls, slips or bridges the handle. It avoids assuming a particular racket outline. It cannot detect its own camera registration error.

[CL484](../cl484_metric_face/README.md) remains the two-view geometry check. That pattern uses eight numbered dots in both views and checks metric consistency. CL557 uses only the registered outside image, a synchronized encoder reading and four approximate corner clicks to locate 81 dots. Its separate target is intended for checking the outside estimate when the wrist has a restricted view. It cannot check the wrist calibration and its lower input burden does not establish better accuracy.

## Synthetic check

Render all 81 dark disks with perspective, four-by-four pixel subsampling, .65 px blur and additive noise with 3 gray levels of standard deviation. Use two rigs, two in-plane rotations, four small rolls and four translations per condition. Give the detector the four approximate outermost dot centers with independent uniform ±1 px errors. Use a projective initialization, local intensity centroids and a rigid fit initialized from a near-horizontal surface. Each method sees the same image for both registration conditions.

| Fixed camera | Registration | Accepted | Median absolute roll error | Worst |
|---|---|---:|---:|---:|
| High | Exact | 32/32 | .183° | .370° |
| Shifted | Exact | 32/32 | .083° | .190° |
| High | .5° error about world Y | 32/32 | .683° | .870° |
| Shifted | .5° error about world Y | 32/32 | .417° | .511° |

Both correctly registered trials passed the synthetic screen. Both misregistered trials failed, **even though the tool accepted all their images**. A small pixel residual measures the fit in camera coordinates. Independently check the camera against gravity and an unrelated surveyed level plane. Real exposure, print accuracy, lens distortion, mounting stability, encoder alignment and target visibility remain unverified. No CL555 score used this method.

## File-only usage

After separate authorization for physical setup, use only a safely supported, unpowered, nearly horizontal surface. Print at actual size with scaling disabled. Verify the 100 mm reference and 88 mm outer center separation along both axes. The square is 100 mm wide with 11 mm pitch and 6 mm disks. Reject any overhang, handle interference or uneven contact. Remove the pattern before any motion. The PDF was checked at 254 dpi for 81 dots and 88 mm center spans within .01 mm.

Keep two files in a private folder. The program never opens a camera. Use a rectified 640 × 480 image with a centered principal point and square pixels.

- `gray.npy` stores a single 480 by 640 unsigned 8-bit grayscale frame.
- `grid.json` contains `outside` in the [CL495](../cl495_guarded_read/README.md) format, five synchronized joint angles `q` in radians and `corners`, four [u, v] pixel coordinates of corner **dot centers** in perimeter order. Start with the approximate top-left, then top-right, bottom-right and bottom-left. Use the same joint direction convention and base coordinates as the table arm fit.

Run `python -m scripts.continual.grid_pose /private/folder` from the repository root. It reports equivalent roll relative to the learned blade pose, total tilt relative to world vertical, and per-coordinate pixel RMS. A rejected or inconsistent survey is inconclusive. Keep the readings separate from control.

Run `python -m scripts.continual.print_grid` with Inkscape to recreate the PDF and `python -m scripts.continual.grid_pose_score` to repeat the simulated study. Primary, 3.04 CPU seconds for the synthetic study.
