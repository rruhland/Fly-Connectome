# CL1319 · New lift policy gains on exchanges and loses on repeats

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/momentum_play.cjs) · [Simulation](../../scripts/continual/momentum_play.py) · [Replay](../../scripts/continual/momentum_play_score.py) · [Data](results.json)

**Keep CL1296.** Both players scored 24 powered hits, distributed 8, 6, 6 and 4 by room. The new player recovered two immediate hits after changes of ball response but gave up a pair and a second hit elsewhere. One new sustained motion warning appeared.

The motor uses the CL1317 weights trained on the other two rooms. During the opening, blend into the part of the pitch command left to the broad controller by the existing short expert. The first optical revision hands this contribution back. Affected activations retain the CL1310 change-of-speed constraint. The same player continues learning its response, visual estimates and rebound ratio. Compare the whole change against CL1296. There was no separate ablation of continued joint learning after the failed screen.

| On the same 32 simulated releases | Original | Early handoff |
|---|---:|---:|
| Powered second contact | 21 | 22 |
| Powered consecutive pairs | 3 | 2 |
| Powered hits on four first drops | 2 | 2 |
| On eight rebound changes | 4 | 6 |
| On 20 other releases | 18 | 16 |
| On eight restored setups (subset) | 6 | 6 |
| Rapid measured reversals/s | 2.00 | 1.87 |
| Median jerk per speed, /s² | 580 | 542 |

The new policy gained on 129606 and 129612, lost the pair on 129604 and lost the second on 129613. Every first difference used the same observations up to that receipt. Later trajectories depend on past behavior, including the loss on 129613 following a gain. Both missed start 129628, left all held controls inactive and scored median one and maximum two. Motion rows use 23 matched seconds. The new warning was on 129625.

Run `python -m scripts.continual.native_batch momentum_play 0 1 2 3` then `python -m scripts.continual.momentum_play_score`. CPU 138.83 s for simulation and 53.29 s for verification.
