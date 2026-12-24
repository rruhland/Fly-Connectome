# CL863 · Shared joint prediction errors failed the transfer screen

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/motor_credit.py) · [Scores](results.json) · [Tests](../../tests/test_motor_credit.py)

Forecast the next measured movement from earlier public prediction errors across pitch joints. Use 8,383 table and 1,872 desk intervals. Keep each online evaluation on its own historical commands. In the first five intervals of eight CL858 baseline openings, the local model averaged .08301° absolute displacement error. Applying the table error correction reduced it to .07268°. Adding desk experience gave .07269°, virtually identical to freezing the combined correction. It missed 13 of 15 immediate reversals. Stop before changing commands.

An exploratory warning when the latest target lies opposite the preceding movement relative to the current encoder flagged 12 of 15 of those reversals with nine false positives. Check necessary braking and held post-motion separately before using it for control. This is replay only. Reproduce with `python -m scripts.continual.motor_credit` using the CL858 environment.
