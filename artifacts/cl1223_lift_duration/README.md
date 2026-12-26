# CL1223 · Deliver speed over a longer part of the approach

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/lift_duration.cjs) · [Simulation](../../scripts/continual/lift_duration.py) · [Verification](../../scripts/continual/lift_duration_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_duration.py)

**Earlier preparation gave three extra powered hits, all on stronger rebounds.** No weak pairs. On [CL1219](../cl1219_response_return/README.md) changing response, all players had 17 powered second contacts on 32 drops, one missed activation, four quiet holds, no sustained preparation flag and a median run of one.

Use the online camera estimate to ask if an approach would fall short of the original 160 mm height goal even at the steady speed demand limit. For such shots, target average paddle velocity over three exchange times ending at the second arrival. Keep the original pitch deadline and the same bounded direct joint output. The early variant can use this readout after the predicted first contact, taking the last observed response or the original estimate. The comparison waits for optical confirmation. Both continue learning joint response. Replay checked every change against an independent convolution of the velocity response and reconstructed the first different decisions.

| Controller | Weak / strong powered hits | Pairs | Through fourth | Best run | Pairs on first offers / 4 |
|---|---:|---:|---:|---:|---:|
| CL1219 carry | 10 / 21 | 6 | 2 | 3 | 1 |
| Begin early | 10 / 24 | 7 | 2 | 4 | 0 |
| Wait for confirmation | 10 / 21 | 5 | 1 | 3 | 1 |

Early applied 193 modified reads and gained 1, 0, 0 and 2 hits by installation. Matched rapid turns fell from 2.96 to 2.78/s and jerk divided by speed from 771 to 713 per second squared. Common second contacts had median rise 60 vs 52 mm. It displaced powered seconds 121913 and 121926 and pair 121928. Waiting modified 53 reads and preserved the earlier powered seconds but lost a triple on 121935. The shorter matched exposure for one comparison can change baseline movement rates. Neither met the weak-pair or retention tests. No change to the standard player.

Run `python -m scripts.continual.native_batch lift_duration 0 1 2 3` then `python -m scripts.continual.lift_duration_score`. Python CPU 290.58 s generation and 87.63 s verification, excluding Node.
