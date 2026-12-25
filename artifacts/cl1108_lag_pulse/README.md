# CL1108 · Changing speed at the same commanded position rescued no misses reliably

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/lag_pulse.py) · [Results](results.json) · [Tests](../../tests/test_lag_pulse.py)

Take all 66 warnings from [CL919](../cl919_landing_freedom/README.md) on archived CL909 and CL914 approaches. At tick four, compare the issued reference to the encoder. Move more strongly along this lag in the first half of the remaining approach and less in the second, preserving the end reference and the tail. Compare reversing the sign and cycling the axes. Scale each axis for remaining headroom. Freeze axes on which a baseline reference already clipped. Verify baseline native outcomes at the same three heights as CL917.

| Motion | CL909 legal / stable of 35 | CL914 legal / stable of 31 |
|---|---:|---:|
| Original | 16 / 6 | 12 / 10 |
| Earlier effort along lag | 16 / 6 | 12 / 10 |
| Later effort along lag | 12 / 5 | 9 / 8 |
| Earlier, rotated axes | 16 / 6 | 13 / 11 |
| Later, rotated axes | 8 / 5 | 9 / 7 |

Every approach changed in both commanded rates and measured joint velocity. At the matched reference just before intended impact, median five-joint velocity change in rad/s was .213 and .161 for earlier effort, .393 and .247 for later effort. Across both signs the lag direction saved zero prior nominal losses at all three heights. Rotated directions saved one on CL914. Stop here. Even hindsight choice among the two lag directions misses the four-per-panel threshold. No live action selection or streak comparison.

Run `python -m scripts.continual.native_batch lag_trials 0 1 2 3` then `python -m scripts.continual.lag_score`. Recorded CPU 55.35 s.
