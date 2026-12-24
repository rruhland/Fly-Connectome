# CL924 · Learning delay helped after the first strike but tied total play

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/delay_play.cjs) · [Trials](../../scripts/continual/delay_play.py) · [Replay](../../scripts/continual/delay_play_score.py) · [Results](results.json) · [Tests](../../tests/test_delay_play.py)

**Keep the existing player.** The generic mixture made seven more active strikes than its frozen counterpart. It tied the existing single model at 23, lost one run through the fourth contact and reduced measured jerk per speed by 15%. The second-contact improvement appeared even with the mixture frozen. Starting from table response weights gave up two strikes on one delayed drop.

| Response | Active second | Pair | Through fourth | Total / in band | Best | Reversals / moving s | Jerk / speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Generic mixture updating | 9 | 5 | 3 | 23 / 2 | 5 | 13.32 | 642 |
| Table mixture updating | 9 | 5 | 3 | 21 / 2 | 5 | 14.33 | 653 |
| Generic mixture fixed | 9 | 5 | 2 | 16 / 0 | 3 | 17.19 | 630 |
| CL902 single updating | 7 | 5 | 4 | 23 / 3 | 6 | 15.17 | 752 |

Each [CL918](../cl918_pending_travel/README.md) joint model considers five onset delays. Every accepted pitch increment and quantized encoder change during play updates the response filters and their relative probabilities. The existing coupled joint readout receives the probability-weighted response. The fixed comparison freezes only these filters. Every offer starts over. No test of retention across drops.

Reuse [CL902](../cl902_ready_response/README.md)'s camera estimates, scripted six-second calibration, preparation and archived single-model scores on twelve simulated releases and four held descents. All prefixes matched. The first contact was passive. Active requires upward racket speed over 50 mm/s and subsequent rise at least 45 mm. Count consecutive active strikes starting on contact two. In band means 140–180 mm. All medians were one. No held or early starts, two missed releases per role. Relative to single the generic learner gained a pair and lost a triple on ordinary delay and lost a pair with the extra 30 Hz interval. The two-second windows include unfinished flights.

Replayed all new commands and independently reconstructed 951 pitch readouts with Python recursive least squares. Run `python -m scripts.continual.native_batch delay_play 0 1 2 3` then `python -m scripts.continual.delay_play_score`. Recorded Python CPU 276.64 s, excluding Node. These are inspected simulation conditions. Real stopping error in CL918 remains unresolved.
