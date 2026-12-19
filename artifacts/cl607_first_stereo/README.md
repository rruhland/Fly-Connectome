# CL607 · Check stereo contribution before initial motion

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/first_stereo.py) · [Verifier](../../scripts/continual/first_stereo_score.py) · [Evidence](results.json) · [Tests](../../tests/test_range_memory.py)

The [file procedure](../so101_first_drop/REAL_TRIAL.md) uses the existing compact CL600 motor. It reports what the camera pipeline actually contributed through the first proposed motion that met the write deadline. It does not use the early projection or command hardware.

On the first second of CL466 RGB, all four modeled cases first proposed movement at tick 10. The original center case supplied only two triangulated current positions among three velocity packets and was flagged. The changed recording supplied all three. When early wrist detections were withheld, the screen flagged both, even with subsequent good imagery. Used CL581 modeled image, encoder, bus and motor times. The RGB recordings remain local.

On CL601, all eight strong-view trajectories had three triangulated current positions by the first write and all eight weak ones had none. These recordings informed the rule. This is a diagnostic of stereo availability only. Three paired positions cannot establish release, accurate depth, a safe mounting, a reliable control loop or generalization to real imagery.

The verifier takes both local simulated capture directories in CL466 order.

Run `python -m scripts.continual.first_stereo_score /private/capture-0 /private/capture-1`. Primary implemented and verified this study. Reported CPU seconds were 3.72.
