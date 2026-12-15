# CL258 · Timing gain fails to repeat on 12 other launches

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/timing_capture.py) · [Branches](../../scripts/continual/timing_trials.py) · [Scorer](../../scripts/continual/timing_score.py) · [Results](results.json) · [Tests](../../tests/test_midflight.py)

Repeat the [CL257](../cl257_midflight/README.md) timing change once on the 29 earned shots from the original player in [CL255](../cl255_serve_games/README.md). All 17 original wins reproduced. 26 post-bounce decisions and writes, 15 from wins and 11 from failures. The same position, velocity and demonstration are retained when only the clock changes. Use the full prediction only in the three full correction arms. The updates use actual earlier incoming observations. Outcomes select subsets in the restricted arms. No alternative outcomes enter a prediction.

| Movement | Legal | Stable | Touch | Saved / displaced | Median clock error in ms |
|---|---:|---:|---:|---:|---:|
| Unchanged | 17 | 14 | 25 | 0 / 0 | 4.94 |
| Timing | 16 | 12 | 24 | 0 / 1 | 1.65 |
| Reversed timing | 17 | 12 | 25 | 1 / 1 | 12.68 |
| Timing with carry | 17 | 14 | 24 | 0 / 0 | 2.37 |
| Timing reset | 16 | 12 | 24 | 0 / 1 | 1.25 |
| Timing wins only | 16 | 14 | 24 | 0 / 1 | 2.27 |
| Timing faults only | 16 | 13 | 24 | 0 / 1 | 3.44 |
| Full | 12 | 10 | 22 | 0 / 5 | 1.65 |
| Full with carry | 14 | 12 | 23 | 1 / 4 | 2.37 |
| Full reset | 11 | 9 | 23 | 0 / 6 | 1.25 |

**No promotion.** Carry again helped the harmful full correction vs direct and reset but trailed unchanged by three. Timing carry passed its narrower comparison to timing and reset by one. It restored the original success on launch 11817, second earned arrival. No write had occurred in that launch. The previous six win measurements and five failure measurements together preserved the award that both restricted controls lost. The clock prediction was 5.64 ms early against the later label, compared with 0.62 ms early for direct timing. The result disappears when that one launch is removed. Carrying all observations never rescued a timing-only shot missed by unchanged. This comparison tests which observations supplied useful measurements. It cannot demonstrate use of the reward sign by the full learner. These are conditional interventions on historical trajectories.

Under CL161 settings use python -m scripts.continual.timing_capture for missing cuts, python -m scripts.continual.timing_trials and python -m scripts.continual.timing_score. 618 native branches, 104.48 CPU seconds including capture.
