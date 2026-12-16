# CL317 · More visual updates helped one physics profile and hurt the other

[Protocol](PROTOCOL.md) · [Feedback](../../scripts/continual/apex_memory.py) · [Paired rolls](../../scripts/continual/apex_memory_trials.py) · [Audit](../../scripts/continual/apex_memory_score.py) · [Results](results.json)

All twelve simulations reached the four-second limit with the ball still up. The three policies scored 44 legal flights each across the four matched starting releases. All used the same table-derived response, attachment history and learned body geometry. The wrist camera provided all ball readings. There was no bounce practice before release. The opening flight matched exactly across each trio. These were two new combinations of ball, arm and contact dynamics on the same centered fixture.

| Model updates during the drop | Flights by release | Mean absolute rise error | Profile A | Profile B | Mean drift |
|---|---|---:|---:|---:|---:|
| Each visible peak | 11, 11, 10, 12 | 1.87 cm | 2.67 cm | 1.08 cm | 0.71 cm |
| First peak only | 10, 12, 10, 12 | 1.91 cm | 2.37 cm | 1.45 cm | 0.47 cm |
| Frozen | 10, 12, 10, 12 | 1.92 cm | 1.46 cm | 2.38 cm | 0.44 cm |

**Stop this update rule.** For flights two through eight, goal 14 cm, the error reduction versus frozen was about 2.5%. Continuous updates more than halved error for B and almost doubled it for A. Profile A has lower gravity and damping, B has higher values. With two launches per profile and multiple properties changing together we cannot attribute this to a particular variable. The larger errors on A include a 23.4 cm rise followed by an 8.5 cm rise on one release. The observed peak was relative to the expected contact plane. The next command adjusted the requested speed by half the corresponding equivalent launch-speed discrepancy. Every visual peak contributed immediately in the online condition. Integrating the last error is risky when individual contacts vary widely.

The CL316 per-cycle visual servo is a viable short simulation baseline without a fixed oscillator. The controller still has a designed goal conversion, a known ball diameter, calibrated wrist and centered release. These tests do not show general learning of bouncing, retention in a subsequent table game, real-time rendering or hardware transfer.

All 2,880 decisions and optical updates reissued from public inputs. A second world verified RGB digests, collisions and motor commands. All rendered loops missed 16.67 ms. Policy p99 1.06 ms with zero policy-only misses. Worker CPU 233.34 seconds. In a scratch CL161 checkout run `python -m scripts.continual.apex_memory_trials SLOT` for 0–3. Audit existing results with `python -m scripts.continual.apex_memory_score`.
