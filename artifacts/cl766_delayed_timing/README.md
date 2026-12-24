# CL766 · Learning from later images did not improve early timing

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/delayed_timing.py) · [Scores](results.json)

**Reject the correction.** At a provisional cue, use the first available rising velocity to revise the estimate of the next collision. At the next positive difference, learn from the new [optical forecast](../cl764_early_rise/README.md). The learner never sees the scoring times. Include the first passive rebound in learning. The first active opportunity on a new drop can already benefit. Test the prediction of the third collision on the original unchanged [CL762](../cl762_rebound_switch/README.md) motions. There is no new behavioral trial.

| Timing errors in ms | Median absolute | Mean absolute | Reordered median | Reordered mean |
|---|---:|---:|---:|---:|
| Provisional only | 23.64 | 26.82 | 23.64 | 26.82 |
| Equal blend with first rise | 34.21 | 49.97 | 34.21 | 49.97 |
| Online intercept only | 28.82 | 29.20 | 27.85 | 28.76 |
| Reset every drop | 25.20 | 31.12 | 25.20 | 31.12 |
| Freeze after two drops | 20.86 | 26.68 | 29.48 | 29.27 |
| Teach with preceding label | 30.37 | 31.11 | 28.86 | 32.01 |
| Continue updating | 23.96 | 28.55 | 26.23 | 27.54 |

The first estimate was valid in 47 of 48 drops. With one fallback to the provisional forecast, 40 predictions arrived at least 100 ms before third contact. None were late. The online correction had lower mean error than the provisional cue in only one of four histories. Its average error in successive blocks of three drops was 31.6, 24.1, 31.6 and 26.8 ms. No consistent improvement with experience.

## Association and ordering

Each independent learner sees twelve distinct releases. The scoring panel uses the same twelve releases in four histories. Its roster alternates both camera conditions and restitution, so those conditions are coupled within each history. As an exploratory check, reorder **only which condition is assigned** at each release. Change restitution after offers 2, 6 and 10 and keep the same blade schedule. Now each history contains all four combinations of camera and restitution three times each. The online model still improved mean timing error in just one history. This is sensitivity to order on reused cases. No independent confirmation. The frozen model's small advantage disappeared.

On ordinary camera releases the provisional prediction was on average 6 ms early under .70 and 49 ms early under .84. On the slower dimmer camera releases it was 33 ms late and 10 ms early. Each seed has only one camera setting. Image timing, lighting and the different release set remain confounded. A useful test will separate observation age and physical rebound under identical incoming motion. Avoid more changes to this regression on these cases.

The ridge fit uses a constant, discrepancy of the early estimate with the provisional time, elapsed time since estimated impact using nominal age, measured height and provisional upward speed. Each revised observation enters the covariance once. Targets come from the first subsequent positive difference with a positive predecessor and a valid crossing. No future or simulator labels. Batches are processed in sensor time order. The original motor, provisional assumptions and clock remain unchanged. About 0.45 Python CPU seconds for the pair of replays excluding startup.

```sh
python -m scripts.continual.delayed_timing
python -m pytest -q tests/test_delayed_timing.py
```
