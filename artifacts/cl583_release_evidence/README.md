# CL583 · Do the bearings support a release?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/release_evidence.py) · [Verifier](../../scripts/continual/release_evidence_score.py) · [Evidence](results.json) · [Tests](../../tests/test_return_pace.py)

The independent release_evidence agent proposed comparing constant velocity and free fall from the first available timestamped rays. Fit an initial position and velocity by least squares perpendicular to each bearing. Compare residuals with and without gravity. Thresholds and timing assumptions are in the protocol. No physical recordings or device interaction.

The first wrist sighting was absent in center, invalidating all four held calibrations. On changed, the ordinary controller proposed at tick 10 on the original simulated fall **and every ordinary negative**. Gravity reduced RMS error from 4.94 to .23 mm on the fall. The diagnostic preserved it with modeled slack 7.27 ms and rejected four noisy held controls, two single-view conflicts and constant descent. A synchronized replay also passed. The fit cannot authenticate exposure or establish safe actuation.

Primary implemented and verified this study. CPU seconds reported by the study were 3.99.

Use the complete simulated CL466 captures and CL524 settings, including the local WRIST_PROFILE for CL584–585. Run `python -m scripts.continual.release_evidence_score /private/center /private/changed`.
