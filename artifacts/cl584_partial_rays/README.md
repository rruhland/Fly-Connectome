# CL584 · Missing one of eight bearings

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/partial_rays.py) · [Verifier](../../scripts/continual/partial_rays_score.py) · [Evidence](results.json) · [Tests](../../tests/test_return_pace.py)

Allow a single missing bearing. Use the first shared detection for calibration and compare each new CL580 prefix to the original public measurements. Both CL466 and both high-camera cases passed at tick 10 with at least 6.73 ms modeled slack. The shifted cases had no shared calibration frame or only five usable observations. No ordinary negative was accepted among the five calibrated records. Each has four held samples, a visible held control, two view conflicts and constant descent. Some failures simply lacked observations.

Replacing the fourth wrist sighting with the third under new noise failed on all five. A full coherent replay passed wherever the fall passed. This disconnected test fails the six-case criterion and cannot serve as a safety interlock.

Primary implemented and verified this study. CPU seconds reported by the study were 22.1.

Use the complete simulated CL466 captures and CL524 settings, including the local WRIST_PROFILE for CL584–585. Run `python -m scripts.continual.partial_rays_score /private/center /private/changed`.
