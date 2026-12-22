# Body 07 · Reversals in a 2.4 second joint experiment

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Held results](test.json) ·
[Predictor](../../../scripts/continual/bounce_response.py) ·
[Simulation](../../../scripts/bouncing/response_score.py)

The learner uses measured joint displacement relative to the first encoder,
and verified targets relative to the first reference. Two acceleration
families each maintain two speed hypotheses with four lags. They integrate
using continuous braking over four nominal substeps per 30 Hz exchange.
The evaluator uses the different, discrete [Control 07](../control07/README.md)
drive and TT1061. Delays and command rate are approximations. Both use a
similar underlying profile assumption. The outcomes are simulation checks.

On 16 held wrist and elbow probes under two changed bodies, 12 response
labels matched, four abstained and none were wrong. The known 10/5 and
10/100 profiles and unseen 35/75 were separated. All four unseen 35/8
probes favored the responsive template despite the gradual actuator label.
Its fit exceeded the predeclared .30° error limit by as little as .0004°.
A delay and a slow reversal can look alike. Abstentions do **not** establish
that a mistaken label will always be caught on another arm.

| Final 22 exchanges, mean absolute displacement error in degrees | Gradual | Responsive | Selection frozen after 49 pairs | Continuing selection | Still |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 16 | 1.2151 | .4204 | .1014 | .1014 | 1.0754 |
| 12 labeled | 1.2000 | .4792 | .0538 | .0538 | 1.0606 |
| Four unresolved | 1.2604 | .2442 | .2442 | .2442 | 1.1199 |

First 49 issued targets and the following encoders select a template.
Each subsequent estimate precedes its encoder update. The selection
improves over either single family on this balanced panel. There was
no measurable extra benefit from continuing selection after the split.
The cases share simulated dynamics and the same command pattern. This is
not evidence of transfer to a physical movement or a bounce.

The attended identification report includes this diagnostic for real
logs. It does not read motor settings or change them. Demo runs use an
instantaneous fake bus and are excluded from automatic interpretation.
No arm is required to reproduce the study. Use the same environment and
sibling fixture as Control 07.

```powershell
.\.venv\Scripts\python -m scripts.bouncing.response_score --dev
.\.venv\Scripts\python -m scripts.bouncing.response_score
.\.venv\Scripts\python -m pytest -q tests/test_bounce_response.py
```
