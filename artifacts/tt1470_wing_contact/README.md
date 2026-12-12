# Forward carry on the remaining fast-wing faults

Nine of 20 prior fast-wing faults had zero legal outcomes across both complete practice banks. This uses all 30 signed edits in TT1450 and all 128 moving finishes in TT1460, paired on the exact TT1430 incoming prefix. The other 11 faults had at least one legal outcome in practice. [TT1430](../tt1430_mixed_cuts/README.md) · [TT1450](../tt1450_wing_lessons/summary.json) · [TT1460](../tt1460_swept_face/README.md)

| Prior contact | Prior wins | Faults with a legal attempt | Faults with zero legal attempts |
|---|---:|---:|---:|
| Interior | 11 | 9 | 5 |
| Rim | 0 | 2 | 2 |
| Miss | 0 | 0 | 2 |

The five remaining interior contacts separated at a median 0.89 m/s forward, versus 2.97 m/s on the prior wins. Their median paddle pitch was 39.8° versus 30.8°. Four projected short of the net under a gravity-only continuation, and the fifth projected 0.64 m outside the left sideline. All five separated at 4.49–5.23 m/s upward. The two remaining rim glances were 94–96 mm from center in the paddle plane and separated toward the learner. The paddle radius was 76 mm. Geometry interpolates archived encoders using the same optical calibration and solver timing as TT1411. The reconstructed paddle centers differed from archived centers by at most 3.3 mm on the seven remaining faults with contact. [TT1411](../tt1411_block_trajectories/README.md) · [Per-shot measurements](summary.json)

At the measured incoming velocity and separation location, a gravity-only target at the opponent-side point (0, 0.50 m) takes a 0.51–1.08 m/s larger velocity change on the four short contacts, even with free choice of impulse direction. The wide contact could reach that target with an approximately 13.7° inward yaw change at the measured impulse magnitude. This calculation assumes gravity alone and a fixed contact location. The archived trajectories supplied the incoming and outgoing velocities. The two practice banks supplied legal outcomes. TT1460 records awards for its alternatives.

For a small physical check, pair the prior drive with independently increased paddle speed along the face normal at onset, for example +0.35 and +0.60 m/s. Combine shoulder and elbow motion with wrist compensation to preserve the impending contact center and the desired face angles. Use a one-shot damped Jacobian solve from public stereo and encoder measurements. Cross the speed change with a more forward and inward face aim in the practice teacher. Record achieved normal speed before touch, paddle-plane offset and outgoing velocity. Include all 11 prior wins in the comparison and hold out recurring launch IDs and release fingerprints before fitting a trigger. TT359 is a precedent for requesting a normal-speed change with pose compensation on a different fault. [TT359](../../scripts/experimental/tt359_normal_drive.py)

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.experimental.tt1470_wing_contact
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_tt1470_wing_contact.py
```
