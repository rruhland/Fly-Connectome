# CL013 · Slower movement across the blade did not predict tolerance

[Protocol](PROTOCOL.md) · [Contact analysis](../../scripts/continual/ball_drift.py) · [Results by arrival](results.json)

The independent review suggested moving the blade with the ball along its face, while keeping enough normal speed to return the shot. Small timing errors would then move the impact point less. We checked that assumption using the pre-impact motion in [CL010](../cl010_coordinated/README.md) and the height checks in [CL007](../cl007_early_recovery/README.md). This measures motion relative to the rotating racket. The earlier [TT95](../tt95_patch_velocity/WINDOW.md) used a learned target for blade patch motion. This screen uses simulator measurements only for diagnosis.

| Panel | Arrivals with legal face hits | Mixed arrivals | Lower speed ranks survivor first | Base ranking | With speed | Base Brier | With speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT2260 training | 15/25 | 9 | 39.9% | 71.2% | 72.9% | .193 | .175 |
| TT2280 | 8/18 | 6 | 34.9% | 85.5% | 83.5% | .141 | .138 |
| TT2290 | 10/18 | 7 | 42.0% | 63.8% | 76.7% | .192 | .157 |
| Later combined | 18/36 | 13 | 38.7% | 73.8% | 79.9% | .169 | .148 |
| Faster subset | 4/17 | 3 | 12.6% | 88.8% | 84.7% | .195 | .195 |

Within an arrival, compare each nominal face win surviving both ±1 mm height shifts against every nominal face win losing at least one. These ranks require both kinds of outcome. Ties score half. Brier error uses all eligible arrivals, averaging each arrival equally. After deduplication, 465 later contacts came from 18 arrivals on 12 launches. Only ten later launches supplied mixed arrivals. No duplicate nominal pre-impact records disagreed on paired survival.

The model controlling for radius, normal closing speed and face tilt gave traversal speed a **positive** coefficient of 0.160 per training standard deviation. Adding speed cut pooled probability error by 12.3% but hurt within-arrival ranking on TT2280 and the fast subset. Among faster shots the test cannot even address 13 of 17 arrivals, where no available movement produced a legal face contact. **Stop the lower-speed objective.** These conditional data also do not show that intentionally increasing this speed helps. No control was changed.

```sh
.venv/bin/python -m scripts.continual.ball_drift
.venv/bin/python -m pytest -q tests/test_ball_drift.py
```
