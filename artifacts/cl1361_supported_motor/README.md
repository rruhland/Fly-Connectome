# CL1361 · Practice inside the observed travel range

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/supported_motor.py) · [Fit](fit.json) · [Replay](../../scripts/continual/supported_motor_score.py) · [Data](results.json)

Apply the [three-update range](../cl1360_command_overlap/README.md) to direct pitch increments based on the previous two issued changes. Leave room for a one-count continuation after a full eight-count increment. Keep the original hardware-independent limits. Train with the CL1345 delayed initialization, samples, practice perturbations, random seed and score. This restricts one statistic of motion. The range alone cannot establish joint motion realism or safety.

On 320 practice selection examples the projected motor achieved 213 powered seconds and 27 pairs vs 229 and 39 for the original unrestricted training. In development replay, use the same 91 active branches of 96 as CL1357. No learning from the evaluation releases during fitting. The retained camera revision and rest of each trajectory come from earlier players.

| Motor | Powered hits / pairs | First hits | Weak hits | Outside range, intervals | Command roughness |
|---|---:|---:|---:|---:|---:|
| Unmodified CL1345 | 73 / 12 | 8 | 23 | 556 | 13.90 |
| Project only | 67 / 10 | 8 | 19 | 0 | 14.83 |
| Practice and project | 73 / 12 | 9 | 21 | 0 | 13.15 |
| Same practice, remove projection | 77 / 14 | 9 | 22 | 505 | 12.32 |

Roughness is the mean squared second difference of issued pitch references over the first 21 exchanges. The retrained projected motor gained five and lost five hits. It scored 14 on short drops, 30 on long and 29 under arm changes. Its commands remained identical under both degrees of the hypothetical saturation. Weak reactions remain a limitation. The result clears the predeclared aggregate screen for a [full camera test](../cl1362_span_motor/README.md).

Run `python -m scripts.continual.supported_motor` and `python -m scripts.continual.supported_motor_score`. CPU 14.61 and 2.60 s.
