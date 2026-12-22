# Vision 12 · Reorienting a camera during play

[Protocol](PROTOCOL.md) · [First attempt](initial.json) ·
[Development](dev.json) · [Nominal](nominal.json) · [Load](load.json)
· [Mixed](mixed.json) · [Estimator](../../../scripts/continual/bounce_pan.py)

At 400 ms the evaluator turned the rendered table camera by 6–9°
horizontally and 1–3° vertically. No change time or calibration truth
entered the learner. In 12 of 12 fresh simulated releases, PAN recovered
and scored at least two additional qualified flights. The same motor
without the camera update ended all 12 attempts after one bounce. On
12 replays of these releases starting with the camera already turned,
all regained the view during the stationary prefix using the original
survey. Each begins with fresh tracking state. There is no automatic
motor restart.

| Mode | Nominal | Load | Mixed | Total | Impacts after 400 ms earning a rise | At 6 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No move, RANGE | 35 | 33 | 60 | 128 | 116 | 5 |
| Turn, RANGE | 4 | 4 | 4 | 12 | 0 | 0 |
| Turn, PAN | 35 | 37 | 62 | 134 | 122 | 5 |
| Already turned, PAN | 45 | 34 | 56 | 135 | 123 | 5 |
| Turn, PAN-FROZEN | 39 | 30 | 56 | 125 | 113 | 4 |
| Turn, PAN-COLD | 20 | 15 | 21 | 56 | 44 | 0 |

All three turned PAN modes got 12 or more initial rises and at least
two further qualified flights per trial. PAN lost four, eleven and one
rises to stable RANGE on 13803, 13903 and 13904. Three PAN trials
eventually ended through optical expiry. The nine-rise gain against
frozen becomes a two-rise loss without the best change on 13901. The
table prior is useful here. The motor update advantage remains uncertain.
The mixed simulation changed gravity, ball mass, drag, contact damping,
available torque, servo gain, armature and actuator delay together.
It cannot stand in for arbitrary hardware faults.

## What changes online

Project the blade center from the encoder pose and the original survey.
A discrepancy above seven pixels starts a tentative rotation. The first
implementation dropped a frame and lost both development trials. The
revision uses the unaltered wrist sighting alone during confirmation.
That observation cannot trigger a release. Two consistent blade bearings
within 115 ms identify the minimal rotation that explains the new view.
Apply it to triangulation and [depth correction](../vision10/README.md).
Keep the original survey for replay. All 12 held turns were confirmed
on the frame captured 467 ms after release. That is the exposure time,
before processing and actuation.

The estimator assumes a visible identifiable blade, a calibrated body,
an unchanged wrist and a fixed optical center. One bearing cannot
determine roll, camera translation, zoom or a new paddle offset. Fast
continuous turns, occlusion and a bad encoder can violate the assumptions.
A darker physical scene lost the outline even while the ball was still
detectable on previews. This is a simulation result only.

## Reproduce

Run `python -m scripts.bouncing.pan_score nominal load mixed` in the
[Vision 09 environment](../vision09/README.md). The development command
`python -m scripts.bouncing.practice --demo-pan` recorded 17 simulated
rises, 16 optical candidates, one turn and 11 depth corrections. Replay
reconstructed 129 observations and 195 exchanges. A separate timed
`bench_practice` run on that file processed 197 simulated exchanges
and returned to hold. Software p95 was 2.01 ms without physical bus
latency or image processing. The recorded 176 active exchanges had
82 distinct proposed vectors, 107 changes of rounded targets and no
gripper changes. The 30 Hz output is a continuous-valued five-axis
increment followed by travel bounds and servo quantization.
