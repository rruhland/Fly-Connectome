# CL764 · The early rise carries information but gives a biased deadline

[Protocol](PROTOCOL.md) · [Estimator and scorer](../../scripts/continual/early_rise.py) · [Records](results.json)

Neither proposed replacement passed. On the same [48 simulated histories](../cl762_rebound_switch/README.md) the first positive difference ordered 21 of 24 matched pairs correctly, with one invalid root counted against it. It typically predicted impact about two frames too early. Waiting one additional image gave a much better forecast. It arrived with 100 ms to spare on 33 of 48 trials, short of the 36 required. At the lower restitution just 13/24 had that much lead and none still had 167 ms.

| Estimate | Valid | Median lead ms | ≥100 / ≥167 ms | Median signed / absolute error ms | Correct order / 24 |
|---|---:|---:|---:|---:|---:|
| Existing provisional estimate | 48 | 219 | 48 / 43 | −8 / 24 | 1 |
| First rising velocity | 47 | 152 | 39 / 17 | −68 / 68 | 21 |
| Two successive rising velocities | 48 | 118 | 33 / 4 | +4 / 7 | 24 |
| Equal blend of first with provisional | 47 | 152 | 39 / 17 | −35 / 35 | 21 |
| Equal blend of second with provisional | 48 | 118 | 33 / 4 | −2 / 13 | 24 |

The provisional prediction on the 47 valid first-rise cases had 25 ms median absolute error. All candidates triggered before impact. An early difference can span descent and ascent, so even a clearly positive difference need not measure the new speed accurately. The paired ranking checks sensitivity only. The existing provisional estimate tied on 23 pairs and differed by just 1.7 microseconds on the remaining one. An actual learner has only one history.

The detector gets the current provisional cue and time-stamped marks. Its clock starts 500 ms before the evaluator's zero. It uses the same assumed 26 mm crossing, one-frame age and table acceleration as the provisional studies. The scorer holds the original movements fixed. Later observations could supervise earlier estimates, provided this beats a simple correction on unseen histories while preserving smoother arm motion. There is no controller or hardware change here.

Use the CL762 environment. About 0.65 Python CPU seconds.

```sh
python -m scripts.continual.early_rise
python -m pytest -q tests/test_early_rise.py
```
