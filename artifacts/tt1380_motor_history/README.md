# Predicting paddle motion from earlier table tennis experience

A nonlinear motor model cut velocity error by **43%** on a five-control forecast. It also improved frame orientation and center position. The extra two history terms failed their separate comparison. The improved motor model alone did not save any shots in [TT1382](../tt1382_measure_response/README.md).

[TT1380](../../scripts/experimental/tt1380_motor_history.py) fitted the next joint increment by ridge regression on fixed random features within each motor. It used 11,435 transitions from 643 earlier strokes, including failures. Training excluded both launch IDs and physical launch fingerprints from the evaluation set. No gradients were used for learning. The 52 unique historical contacts supply five recorded reference increments leading up to the last complete tick before impact. Both estimates and targets use the same TT1065 encoder map. The referee selected the endpoint, so this checks response given commands, without testing when to hit.

| Fit | Center RMS in mm | Velocity RMS in m/s | Normal RMS in degrees |
|---|---:|---:|---:|
| Deployed TT691 | 14.45 | 0.258 | 1.78 |
| TT689 refit | 13.22 | 0.232 | 2.15 |
| Larger local basis | 7.12 | 0.146 | 0.91 |
| Same width with earlier command and motion | 9.50 | 0.162 | 2.93 |

The larger fit improved velocity on both panels. Width, ridge strength and random basis all changed. This comparison does not isolate the effect of width. The angles come from the encoder map and need not match actual free-paddle orientation.

[Protocol](protocol.json) · [Model](model.npz) · [Results](summary.json) · [Checks](../../tests/test_tt1380_motor_history.py)
