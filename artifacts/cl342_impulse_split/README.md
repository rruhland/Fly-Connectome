# CL342 · Why the ball comes up short

[Protocol](PROTOCOL.md) · [Projection](../../scripts/continual/impulse_split.py) · [Results](results.json)

65 of 77 offers in CL312 online, CL314 hold and CL340 produced contacts with recorded incoming and separating velocities. CL303 drag projection from the recorded departure matched 64 of 65 observed legal outcomes. The projection classified one real win as a miss. The grouping repeats some openings. Treat these as diagnostics on historical development runs.

| Actual outcome | Cases | Measured | Correct magnitude | Correct direction | Both |
|---|---:|---:|---:|---:|---:|
| Own half in CL312 and CL314 | 7 | 0 | 2 | 4 | 7 |
| Own half in CL340 | 6 | 0 | 2 | 2 | 6 |
| All legal | 45 | 44 | 40 | 44 | 45 |

Columns count projected legal shots after replacing components of ball velocity change with components of the desired impulse at the actual exit point. Neither isolated correction passes. The ideal direction calculated at the original camera cue differed from the desired direction at separation by a median 0.79° on the 13 short returns. The corresponding median was 1.33° for requested face orientation and 6.42° for actual impulse direction. Median actual contact was 0.19 control ticks early. On legal shots those angles were 0.87°, 1.70° and 3.47°. Execution and contact physics together introduce substantial discrepancies. Even a perfectly aimed impulse can still be too weak.

These substitutions are unrealizable counterfactuals until tested with motors. No native labels were used by a controller. Run `python -m scripts.continual.impulse_split` and `pytest tests/test_long_attribution.py -k impulse`. Analysis took 0.25 CPU seconds.
