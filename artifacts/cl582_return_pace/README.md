# CL582 · Learning the value of pace in live play

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/return_pace.py) · [Verifier](../../scripts/continual/return_pace_score.py) · [Evidence](results.json) · [Tests](../../tests/test_return_pace.py)

The [i-Sim2Real exchanges](https://proceedings.mlr.press/v205/abeyruwan23a.html) motivate influencing the next arrival by changing pace. Fit a direct joint response from 80 usable CL468 B encounters and estimate next arrival difficulty from 221 previous examples. Training identifiers are separate from this reused development roster. Keep the assisted cue, recovery, movement bank and CL486 optical adaptation in all players. Only online updates its additional choice from outcomes. Every new game has a native replay. The scorer reconstructs credit and checks the resulting choices.

| 24 starts each | Total | Median | Immediate failures | Best | First 12 / last 12 | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|
| Online | 46 | 2 | 6 | 6 | 21 / 25 | 46/46 |
| Random | 54 | 2 | 6 | 7 | 27 / 27 | 53/54 |
| Intended faster | 38 | 1 | 6 | 7 | 12 / 26 | 38/38 |
| Intended slower | 58 | 2 | 5 | 8 | 27 / 31 | 58/58 |
| CL523 rolling | 42 | 1.5 | 5 | 6 | 23 / 19 | 42/42 |

The learner used 69 preceding outcomes at 70 decisions. The last loss awaits a new start. Against rolling it lengthened six starts, shortened five, lost opening 6596 and rescued none. Removing the best gain changes +4 to −1. The learner lost to randomized on both halves. The single opponent miss under random preserved the streak.

The physical effect failed its own test. Intended faster increased departure speed on 12/24 paired openings with median difference −.0026 m/s. With unchanged optical revisions it was 12/23 and +.0042 m/s. On 18 comparable next arrivals, faster saved two and lost six with median estimated success difference −.019. These labels do not establish control of speed. Stop before retuning credit.

The online opponent changed multiple measured axes 36 times including 21 consecutive instances. Changes by placement, depth, pace, angle, rise and spin were 22, 26, 33, 7, 18 and 26. All 46 replies used the first candidate. Six low selections and 13/33 rebound searches with a reachable option limit coverage claims. Policy p99 was .76 ms across 7,675 cycles. The whole simulated loop p99 reached 28.85 ms with 721 late cycles. Neither real-time deployment nor a fresh qualification follows.

Primary implemented and verified this study. CPU seconds reported by the study were 1037.94.

First run `python -m scripts.continual.return_pace practice`. Use CL524 settings. Run `python -m scripts.continual.native_batch return_pace 0 1 2 3`, repeat the batch with 4 5 6 7 for replay, then `python -m scripts.continual.return_pace_score`.
