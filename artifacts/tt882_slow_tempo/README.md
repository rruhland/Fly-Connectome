# Learn the tempo of the slow stroke from earlier examples

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt882_slow_tempo.py)

Several slow strokes made contact and landed on the arm's own half. To isolate swing speed, learn a time scaling about the camera's projected crossing. For each of 15 successful TT765 teaching movements, reconstruct the learner's release on the teacher history. Use the component of the difference between taught and predicted drives along the derivative of the drive with respect to pace. Fit one shared scalar with least squares. The estimate was −0.166, which slows the movement around crossing. Preparation, release and control gains stay fixed.

Reproduce the issued commands and evaluate all 53 actual slow activations from TT848, TT850, TT865 and TT856. The original model matched 51 of 53 native awards. Original rehearsal 41 legal, fitted pace 36 and opposite pace 40. Fitted pace recovered one TT856 miss but lost six wins elsewhere. Stop without tuning. The 15 teaching trajectories are separate from the 53 tests.

Run `python -m scripts.experimental.tt882_slow_tempo run`. Cost 18.2 CPU seconds.
