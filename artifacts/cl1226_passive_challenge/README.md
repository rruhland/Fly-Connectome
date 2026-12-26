# CL1226 · Poor framing limits passive calibration

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/passive_challenge.py) · [Results](results.json) · [Clip review](../cl1225_passive_view/README.md)

The [CL1225](../cl1225_passive_view/README.md) peak estimator processed the recorded ball and face marks in order. No preselection of visible frames. The evaluator checked release authorization, encoder command history and labels separately. Reference here is the simulated normal rebound coefficient. CL1225 used a vertical speed ratio. Tilt and motion can make these differ.

| Simulated stationary paddle after denied start | Offers | Peak estimates | Peak median absolute error | CL1132 estimates | CL1132 median absolute error |
|---|---:|---:|---:|---:|---:|
| Original CL1132 histories | 21 | 13 | .030 | 15 | .020 |
| CL1188 high and low plus CL1199 guided | 17 | 5 | .024 | 10 | .023 |

Both peak coverage figures miss the 75 percent target. No stationary five-frame hold was available to the clip review on 17 of 20 abstentions. On 12 mutually estimated cases in the original group, mean absolute errors were .0291 peak vs .0289 interval. The additional set had only three mutual cases. [CL1132](../cl1132_quiet_rebound_play/README.md) requires a second low, elapsed time, curvature from earlier experience and evidence of an unchanged command. The peak review can use ordinary stills.

**Use only clips already known to have a stationary paddle.** The peak estimator gave no estimate on 28 held sequences. Given activated histories deliberately outside its intended scope it returned a number on 21 of 107 and 9 of 79. A quiet-looking blade in one view cannot prove stillness. No real-world validation, motor connection, launch permission or automatic update to a player.

Run `python -m scripts.continual.passive_challenge`. Python CPU 2.81 s.
