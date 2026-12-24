# CL933 · The simulated arm approached more smoothly on every matched shot

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/measured_approach.py) · [Results](results.json) · [Tests](../../tests/test_pace_games.py)

Across the 23 [CL932](../cl932_pace_credit/README.md) shared incoming shots against original, learned pace lowered measured peak jerk on all 23. Mean peak jerk fell by 53.5%. Mean jerk relative to speed fell by 38.6%. This is a simulated encoder result in the approach phase only. The comparison includes no contact impulse, post-strike settling or physical trial.

| Five-joint measure | Original mean | Carry mean | Lower / higher |
|---|---:|---:|---:|
| Path length, rad | 1.602 | 1.627 | 4 / 19 |
| Peak speed, rad/s | 3.80 | 3.20 | 21 / 2 |
| Peak jerk, rad/s³ | 4,237 | 1,970 | 23 / 0 |
| Jerk norm / speed norm, 1/s² | 464 | 285 | 23 / 0 |
| Direction reversals | 1.26 | 1.26 | 6 / 5 |
| Command variation | 2.47 | 2.39 | 17 / 6 |
| Sum of squared second differences | .260 | .050 | 23 / 0 |

Compare from three 60 Hz readings before the first different command through the last shared sample before either paddle contact, bounded by termination or 46 cycles past the cue on misses. Each pair uses the same time interval. Ignore reversals with either speed below or equal to .06 rad/s. There were 25–64 cycles after the first different command. The one identical launch is the shared opening loss.

## Observed shot mix

The cue forecasts separate low shots below 1 m and descending faster than .7 m/s, high shots above 1.25 m and the remaining follow-ups. Entries are legal returns over offers. Openings count actual feeds. The earlier shot changes the subsequent trajectory, so each column contains a different set of incoming shots.

| Forecast | Original | Carry | Fixed | Cold |
|---|---:|---:|---:|---:|
| Opening | 23/24 | 23/24 | 23/24 | 23/24 |
| Low descending | 1/11 | 1/5 | 0/6 | 1/8 |
| High | 43/49 | 33/43 | 35/41 | 21/28 |
| Other | 108/115 | 79/88 | 87/98 | 73/82 |

Low descending shots remain a problem even with earlier motion. The carried player reached the ball on only two of five. Ten high shots and nine other follow-ups also ended games, so fixing low shots alone would leave most losses.

Run `python -m scripts.continual.measured_approach`. Recorded CPU 1.01 s.
