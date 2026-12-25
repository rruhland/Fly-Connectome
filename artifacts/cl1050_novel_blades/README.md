# CL1050 · Startup calibration transferred to three unfamiliar vibration responses

[Protocol](PROTOCOL.md) · [Simulation and scoring](../../scripts/continual/novel_blades.py) · [Results](results.json)

**The local startup lesson lowered first-motion correction error from 33.70 to 18.87 mm/s and early held-speed prediction error from 39.89 to 16.77 mm/s.** The comparison uses the original table filter bank. The arm played no new games here.

For each of four CL1029 command histories, replay preparation and the first four offers under four blades. Keep camera conditions paired across blades within each history. Render fresh external views of startup with varied camera roll, tilt, offset, shutter, clock jitter and delivery. Use CL1024 and CL1049 unchanged. Flexible conditions use off-grid frequencies and damping. Slow and fast have respective angular frequencies of 11.5 and 27 rad/s. The mixed blade superposes modes at 13 and 37 rad/s. These are simulated stresses in a related physical family. The fitter can represent only one mode.

| Mean absolute error in mm/s | Cases | Local startup | Bank | Other three tools averaged | Rigid assumption |
|---|---:|---:|---:|---:|---:|
| First movement | 16 | 18.87 | 33.70 | 35.00 | 32.22 |
| Next three movements | 48 | 13.77 | 23.51 | 24.35 | 22.65 |
| Early held velocity | 60 | 16.77 | 39.89 | 28.56 | 27.44 |
| Confirmed held velocity | 60 | 36.56 | 50.89 | 59.77 | 57.17 |

Movement rows cover 30 Hz vertical velocity corrections relative to a rigid hand over the full recorded motion. For the first movement the error changed from bank to local by tool as follows. Rigid 23.25 to 1.96, slow 54.07 to 28.98, fast 26.89 to 24.79, mixed 30.58 to 19.74. The rigid assumption naturally wins on a rigid tool. The fitted gains understate the actual coupling on all flexible tools. The worst later forecast condition was the slow tool at 57.65 mm/s after optical confirmation.

For forecasts, hold the current references at the original public decisions and measure the simulated blade at the predicted instant. Replicated drops share motions and their recorded public readouts. The new dynamics affect blade motion only. The number of independent camera and drive histories is four. This does not demonstrate successful bouncing or faster skill learning on real hardware.

Run `python -m scripts.continual.novel_blades`. 49.60 Python CPU seconds excluding Node and a repeat to separate the rigid setup's fitted response from the zero correction in the report.
