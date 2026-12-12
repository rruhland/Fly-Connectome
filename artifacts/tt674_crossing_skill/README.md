# Retrieve movements by predicted crossing

At a fixed cue +10, predicting the time and location of arrival gave **134/148 nominal legal returns vs 133 using the original camera coordinates**. Five saves and four losses, with ten fewer good setups. It did not help on oblique approaches. Stop before transfer.

| Readout | Legal | Estimated good setups | Lateral / 51 | Slow / 11 |
|---|---:|---:|---:|---:|
| Current position and velocity | 133 | 83 | 43 | 7 |
| Crossing time, width and height | 134 | 73 | 42 | 6 |
| Crossing plus direction and speed | 132 | 79 | 41 | 5 |

Fit local affine regressions on the same 960 earlier TT476 feedback movements. Predict the crossing at depth −1.53 m from public position and velocity with a short free-flight projection. The action uses no target paddle coordinates. The nominal evaluator always receives the original measured packet. Baseline scores matched TT671 within 1e−8. The three readouts took 7.5 CPU seconds to grade.

[Protocol](protocol.json) · [Results](practice.json) · [Implementation](../../scripts/experimental/tt674_crossing_skill.py)

```bash
python -m scripts.experimental.tt674_crossing_skill practice
```
