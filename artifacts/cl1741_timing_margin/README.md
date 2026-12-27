# CL1741 · Shift each release while preserving actual motion

**All 13 offsets favored the combination on the earlier panel. Three favored the original on the new panel.** The stronger score on the new panel fell below both the original and the combination with only startup timing once each drop had to survive all 13 offsets.

[Plan](PROTOCOL.md) · [Reconstruction](../../scripts/continual/timing_margin.py) · [Complete mechanical histories](results.json.gz) · [Tests](../../tests/test_timing_margin.py) · [Release changes](../cl1743_flight_factors/README.md)

| Roster | Player | At recorded time 45 / 50 mm | Total of per-drop minima 45 / 50 | Reach 1 / 2 / 3 at minimum 45 |
|---|---|---:|---:|---:|
| [Earlier](../cl1736_coupled_timing/README.md) | Original | 36 / 34 | 30 / 30 | 20 / 8 / 2 |
| | Calibration | 36 / 33 | 30 / 29 | 20 / 9 / 1 |
| | Timing | 34 / 34 | 31 / 31 | 22 / 6 / 3 |
| | Both | 39 / 38 | 34 / 33 | 22 / 10 / 2 |
| [New](../cl1737_timing_transfer/README.md) | Original | 26 / 25 | 25 / 23 | 19 / 5 / 1 |
| | Calibration | 27 / 26 | 25 / 22 | 19 / 6 / 0 |
| | Timing | 26 / 25 | 25 / 23 | 19 / 5 / 1 |
| | Both | 27 / 27 | 26 / 22 | 20 / 6 / 0 |
| | Both, first timing | 27 / 26 | 25 / 24 | 19 / 6 / 0 |

The earlier combination added minimum lifts on 172605, 172611, 172614 and 172624 with none lost. On the new setups 173731 and 173733 improved, while 173720 lost a third. Even at the recorded time all gains came on one new setup. On the missed opening of 173731 the original paddle reached 42 mm/s and 43 mm rise. The combination passed both requirements then fell short on rise. On 173712 and 173714 the release check remained closed. All four opening failures including these two, the expiry on 173710 and very slow blade on 173728 stayed in the grade. No physical replay may authorize action on those frames.

Replay each history including preparation, inactive intervals and both actuator switches. Verify positions and contacts against the recorded player. Evaluate the same commands at 600 Hz offsets ±6 steps and use an extended contact plane only to diagnose the next missed crossing. The 24 earlier timing-only commands diverged from [CL1735](../cl1735_local_timing/README.md)'s archived-camera predictions on ten drops, for 310 differing frames. The combination diverged on nine for 116 frames. Five combined drops changed at least one offset score. The resulting minimum fell from the projected 35 to 34. Changed timings use fixed command histories. They do not rerender or learn from the altered launch.

From the repo root with generated results absent, use the [CL1725 environment](../cl1725_preparation_effect/README.md). The retained run used 106.03 CPU s. A second copy under the earlier CL1737 module name took 109.61 CPU s. All reconstructed rows matched.

```sh
.venv/bin/python -m scripts.continual.timing_margin
.venv/bin/python -m pytest -q tests/test_timing_margin.py
```
