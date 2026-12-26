# CL1182 · Startup angle estimates saturated at three degrees

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/grip_range.py) · [Results](results.json) · [Tests](../../tests/test_launch_play.py)

**On 32 simulated calibrations, allowing the original fit to report up to ±8° reduced mean error from 1.26° to .57°.** [CL1003](../cl1003_stroke_view/README.md) originally tested smaller angles. Its estimator used synthetic examples up to ±4° and clipped the output to ±3°. The original prediction matched the stored estimate on every setup.

Keep the three sets of side images and the quantized encoder readings from the existing setup motions. Estimate the attachment with the same nominal kinematics and quadratic fit on 8,192 synthetic camera and disk examples. Extended changes the reporting bound. Broad also doubles practice range to ±8°. Static uses the initial view only with broad practice. The reference cap stays at 18 counts per pitch joint. Residual assumes that reference can be reached, with no actuator lag or flex.

| Calibration | Mean error ° | ≤3° mounts, 14 | Larger mounts, 18 | Worst error ° | Within 1° / 32 | Mean reference residual ° |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1.261 | .532 | 1.828 | 3.300 | 16 | 1.316 |
| Extended | .569 | .535 | .594 | 1.239 | 28 | .619 |
| Broad | .674 | .453 | .845 | 1.822 | 25 | .572 |
| Static | 2.787 | 1.277 | 3.961 | 5.678 | 5 | 2.773 |

One first setup per group from CL1006, 1029, 1072, 1148, 1159, 1164, 1170 and 1175. All 32 input hashes were distinct. These panels share simulation assumptions and have already been studied. Omitting any panel left at least .522° of advantage for extended vs original and .055° vs broad. Broad had slightly lower reference residual. Static got the sign wrong five times. The simpler extended estimate extrapolates beyond its training range, so this needs new geometries and physical observation before any hardware claim. [CL1183](../cl1183_range_play/README.md) checks play.

Run `python -m scripts.continual.grip_range`. 12.00 Python CPU seconds excluding Node.
