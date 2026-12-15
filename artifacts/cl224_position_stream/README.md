# CL224 · Four online gains on different launches, and a limit under delay

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/position_stream.py) · [Native trials](../../scripts/continual/position_trials.py) · [Scorer](../../scripts/continual/position_score.py) · [Results](results.json) · [Tests](../../tests/test_arrival_clock.py)

The [CL223 observer](../cl223_arrival_clock/README.md) and [CL222 practiced joint paths](../cl222_path_condition/README.md) transferred to 57 earned shots from [CL163](../cl163_pan_games/README.md). All 28 launches differ from the practice and earlier comparison launches. Each of two streams starts with the same prior. On each input, choose one movement before observing the rest of that ball's track. Update from later incoming observations. All tracks provided a measurement before the racket could affect it. The same historical incoming packets are assumed available across alternative movements. This assumption needs live testing.

### Given public position and velocity

The continued learner scored **38/57**, including 26 stable, against 34 with 23 stable from the same observer frozen. Online gained three on one panel and one on the other with zero displacement. The four gains were on the first earned shot of launches 15341, 12936, 3832 and 12087. None of these launches had appeared in the stream before its gain. Three gains held on both ±1 mm shifts. Dropping the most favorable launch leaves +2 on A and zero on B. This is a promising secondary comparison. The preregistered test for advancing the fused interface was frozen versus drag and overall stable versus stock, which passed.

| Player | A legal / stable of 28 | B legal / stable of 29 | First five A / B | Gains / losses vs frozen over 57 |
|---|---:|---:|---:|---:|
| Original CL163 reference | 13 / 11 | 16 / 10 | 2 / 2 | 8 / 13 |
| Drag | 11 / 10 | 16 / 13 | 1 / 2 | 5 / 12 |
| Updating cold | 14 / 10 | 18 / 15 | 1 / 3 | 7 / 9 |
| Acquired frozen | 16 / 12 | 18 / 11 | 3 / 2 | 0 / 0 |
| Continue updating | 19 / 14 | 19 / 12 | 3 / 2 | 4 / 0 |
| Frozen with two initial ticks held | 14 / 8 | 10 / 8 | 3 / 1 | 3 / 13 |

Against the original reference, updating gained 15 and displaced six. It tied frozen on both first shots, winning A and losing B. The 103-shot prior belongs to the flight predictor. Even the cold comparison has the 248 practiced movements. The update target comes from the ball track on both wins and faults. The result cannot establish the individual benefit of either outcome class. Median combined errors against the later public estimate went from 30.0 to 28.7 mm on A and 30.3 to 32.9 mm on B with continued updates. Increased accuracy at the median is an unreliable proxy for the return itself.

### Remove velocity and wait two ticks

At the same paid cue keep only positions, then estimate velocity from a pair of 3D positions 33 ms apart. Hold the joint reference for two ticks and resume at step three of the selected program. The earlier point is unchanged. Check that using the public credit and position threshold alone gives the same onset. This emulates a change of input upstream of stroke control. It still uses simulated camera tracking. A raw RGB tracker, event camera or wrist-only view could have different noise and occlusion.

| Player | A legal / stable | B legal / stable | First five A / B |
|---|---:|---:|---:|
| Drag | 12 / 8 | 11 / 9 | 1 / 2 |
| Midpoint correction | 10 / 7 | 10 / 9 | 2 / 2 |
| Cold updating | 14 / 10 | 12 / 9 | 2 / 1 |
| Frozen | 11 / 8 | 12 / 9 | 2 / 1 |
| Continued ordinary update | 13 / 9 | 13 / 9 | 2 / 1 |
| Fast correction | 13 / 9 | 12 / 8 | 2 / 1 |
| Fast reset per launch | 12 / 8 | 12 / 9 | 2 / 1 |
| Fast wins only | 14 / 7 | 9 / 5 | 2 / 1 |
| Fast faults only | 12 / 9 | 10 / 7 | 2 / 1 |
| Last residual | 13 / 10 | 14 / 10 | 2 / 1 |

The fast correction learns a velocity-dependent residual on top of the prior. It displaced two wins while saving four on A and swapped one for one on B. It failed the gate. Stop this adaptation variant. The delayed fused control lost ten net compared with full-speed frozen. Position-only frozen lost one more in aggregate. A priority is recovering two controls of movement time. This comparison cannot distinguish holding the joints from skipping the first two planned movements.

### Recheck

Use the CL161 environment from the repository root. Run `python -m scripts.continual.position_trials` for missing shards and `python -m scripts.continual.position_score` to verify them. All 57 reference outcomes and alternative starting prefixes matched between the two interfaces. 1,985 branches, 85.38 worker CPU seconds, excluding prior captures. An interrupted run produced two position-only shards costing another 39.63 worker seconds. Both reproduced array for array after fixing a list conversion in the fused control.

The original player supplied the state before each shot, including its own recovery. After an alternative wins or loses we still use the original next input. These data cannot establish rally lengths, arm recovery after the new movement or performance against the changed opponent reply.
