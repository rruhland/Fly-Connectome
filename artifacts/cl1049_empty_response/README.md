# CL1049 · The ordinary startup movement gave a useful blade estimate before the first drop

[Protocol](PROTOCOL.md) · [Calibration](../../scripts/continual/empty_response.py) · [Results](results.json)

**With no extra movement, the estimate cut first-drop speed correction error from 38.88 to 19.46 mm/s.** Only four simulated setups and eight evaluation instants. During the existing 3.67 s empty movement take 110 encoder readings and the delivered centers of the paddle in the fixed camera. Align the observations using the previously learned CL1024 age estimate. Fit both image axes to the two visible components of nominal hand translation plus a possible damped response. Estimate coupling by projecting residual movement onto the direction of vertical motion in the image. No ball, physical tool label or camera scale is supplied. The approach assumes SO-101 kinematics and a broadly lateral camera.

| CL1029 endpoint, mean absolute mm/s | Startup | Original table estimate | First-drop lesson |
|---|---:|---:|---:|
| First four releases, retrospective | 19.46 | 38.88 | Unavailable |
| 43 later releases with events, retrospective | 15.12 | 30.35 | 7.97 |
| Later flexible, retrospective | 27.30 | 43.85 | 11.45 |
| Later rigid, retrospective | 3.49 | 17.46 | 4.64 |
| Early held velocity, 36 forecasts | 10.98 | 25.68 | 12.57 |
| Confirmed held velocity, 35 forecasts | 24.09 | 42.98 | 15.17 |

Retrospective rows use CL1029 adaptive histories with exact event times and later encoder samples in the evaluator. Compare [CL1038](../cl1038_tool_modes/README.md). The short-filter column in the machine record here is zeroed and equivalent to the rigid reference. Prospective rows use [CL1040](../cl1040_pending_lift/README.md) startup histories. Switching the calibration between mechanisms raised errors to 44.07 and 69.41 mm/s. The learned flex gains of .28 and .40 underestimated the simulated .65. The actual paddle needs separate verification. [CL1050](../cl1050_novel_blades/README.md) tests different mechanics.

Run `python -m scripts.continual.empty_response`. 1.83 Python CPU seconds excluding Node.
