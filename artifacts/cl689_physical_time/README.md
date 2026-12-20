# CL689 · Preserving the last part of a movement in real time

[Protocol](PROTOCOL.md) · [Transfer](../../scripts/continual/physical_time.py) · [Verifier](../../scripts/continual/physical_time_score.py) · [Evidence](results.json) · [Tests](../../tests/test_reply_history.py)

Compare how to use the same 140 stable examples on 93 CL510 approaches. One change preserves sample spacing in the last 12 cycles before the forecast, capped at half the shortest duration. The other transfers velocity, lag and last command at native scale there, with a duration adjustment earlier. Each arm recalculates commands from live joint measurements. As in CL673, the initial forecast, posture and direction are supplied. All three controls matched the earlier native data. Reconstructed every command. Stable requires the same outcome at nominal and both ±1 mm heights.

| Arm | Legal | Stable | Slow legal / stable of 10 | Stable openings |
|---|---:|---:|---|---:|
| Rolling | 69 | 64 | 4 / 4 | 19 |
| CL640 | 60 | 52 | 3 / 3 | 15 |
| CL673 stable only | 69 | 59 | 4 / 4 | 17 |
| Spacing | 70 | 60 | 5 / 4 | 17 |
| Scale | 68 | 60 | 4 / 4 | 17 |
| Both | 68 | 61 | 4 / 4 | 18 |

Both changes together lost one nominal win in the first half and tied the second. Neither slow reliability nor the total met the criterion. Stop modifying the clock. The ten slow cues had forecasts of at least .60 s.

Run `python -m scripts.continual.native_batch physical_time 0 1 2 3` then `python -m scripts.continual.physical_time_score`. Primary implementation and analysis. CPU 92.74 s.
