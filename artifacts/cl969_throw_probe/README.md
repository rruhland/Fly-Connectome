# CL969 · The learner was attributing a sideways throw to the grip

[Protocol](PROTOCOL.md) · [Teaching intervention](../../scripts/continual/throw_probe.py) · [Replay](../../scripts/continual/throw_probe_score.py) · [Results](results.json) · [Tests](../../tests/test_throw_probe.py)

**Changing only the initial sideways velocity by 100 mm/s shifted the inferred grip by 1.69° on average. Subtracting motion estimated strictly before the first visible low reduced the mean absolute shift to .24°.** All seven usable pairs shifted the original estimate in the direction of the throw. On one pair neither drop activated the estimator. Retain it in play scores.

An independent reviewer noticed the association in [CL965](../cl965_arc_drift/README.md) and suggested paired interventions and a correction. The earlier drift estimate could include the first rise. Here the observer uses already delivered images from detected departure to strictly before the first visible low, after finding it from a later image. Fit horizontal location to time and vertical location with an intercept, using at least four marks. Subtract the horizontal time coefficient in held radii per second from the measured drift before applying the unchanged CL964 slope. This is feedback for the next drop. Unknown launch velocity and angle stay in the evaluator.

## Eight matched neutral probes

One prior teaching drop with −50 or +50 mm/s along the shaft, then an identical launch from the same grip with zero velocity on that axis. Two grips per room, level and ±1°. Two seconds per probe. The two signs share all eight probe starts.

| Previous experience | Mean absolute tilt | Two / three consecutive active hits from contact two | Active hits | Median longest | Open |
|---|---:|---:|---:|---:|---:|
| Reset | .50° | 5 / 2 | 19 | 2 | 2 |
| Original − | .64° | 7 / 4 | 24 | 3 | 3 |
| Original + | .66° | 6 / 2 | 18 | 2 | 1 |
| Corrected − | .18° | 7 / 5 | 26 | 3.5 | 4 |
| Corrected + | .20° | 6 / 5 | 25 | 3.5 | 4 |

All probes activated without premature motion. Four additional three-hit sequences across the two signs with no loss. No gain on two consecutive hits. Fails that predeclared criterion. These results motivate retaining the correction as an experiment. A new test should vary how consistently the same person releases the ball. A repeatable throw bias can be useful in the next action even when it is a poor estimate of the grip.

Run `python -m scripts.continual.native_batch throw_probe 0 1 2 3` then `python -m scripts.continual.throw_probe_score`. Verify both pre-release histories, recompute the estimate by residualizing time, replay commands, simulated contacts, stops and all alternative probes. 212.00 Python CPU seconds excluding Node.
