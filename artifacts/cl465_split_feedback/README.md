# CL465 · Different parts of the inverse helped different drops

[Plan](PROTOCOL.md) · [Movement](../../scripts/continual/split_feedback.py) · [Recount](../../scripts/continual/split_feedback_score.py) · [Results](results.json) · [Tests](../../tests/test_split_feedback.py)

Maintain two CL413 inverse motors with the same initial coefficients. One retains the table evidence, the other has fresh diagonal uncertainty. Both observe the same executed history and intended rates. At every tick take tracking error and measured speed coefficients from one, and reference displacement and requested movement coefficients from the other. This changes how quickly each mapping adapts. The CL442 readout still takes only an incoming ball cue, with no requested bounce placement or height.

| Fast coefficients | Center | Changed | First different write vs CL460, ticks | Peak over 50 ms, °/s |
|---|---:|---:|---|---|
| Neither, CL460 | 8 | 3 | — | 14.7 / 13.9 |
| Both, CL462 | 7 | 6 | 78 / 16 | 30.0 / 27.3 |
| Tracking only | 10 | 3 | 130 / 64 | 16.0 / 13.9 |
| Movement only | 7 | 6 | 78 / 16 | 24.7 / 27.6 |

**Stop this split.** Movement reproduced the earlier gain on the combined release, but it also reproduced the lost flight on center. Tracking reached ten on center without improving the changed drop. No single option reached both thresholds. Selecting the best per release after seeing these results would require information the learner does not have. All four ended at the rim or underside before the six-second cap. Independent command reissue and clearance passed. All rendered loops missed the 16.67 ms deadline.

Use [CL449 setup](../cl449_async_views/README.md), run `python -m scripts.continual.native_batch split_feedback 0 1`, then `python -m scripts.continual.split_feedback_score`. Primary, 79.98 CPU seconds.
