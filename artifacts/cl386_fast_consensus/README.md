# CL386 · Exact actions with less repeated work

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/fast_consensus.py) · [Replay](../../scripts/continual/fast_consensus_score.py) · [Timing](results.json)

Share the archive comparison across the five selected movements, compute their individual changes directly, batch servo commands and use the third order statistic per joint. Matched all 23,762 control calls, 221 cues, request records and memory counts across all 72 CL384 games.

| Policy only | Median ms | p99 ms | Maximum ms | Over 16.67 ms |
|---|---:|---:|---:|---:|
| Original | .0041 | .403 | 62.12 | 2 |
| Batched | .0040 | .246 | 22.29 | 3 |
| Original cue | 6.75 | 11.34 | 62.12 | 2 |
| Batched cue | 4.38 | 17.67 | 22.29 | 3 |

Retain the equivalent implementation under the pooled p99 rule. Cue p99 worsened in this run. Active calls include the cue. Their p99 dropped from 6.41 to 3.83 ms. Matched single-core replay after warmup with order alternating by role, concurrent machine activity possible. No camera or physics included. See [live loop](../cl384_live_consensus/README.md) for the outstanding camera cost. No guarantee of real-time operation.

Under CL161 settings run `python -m scripts.continual.fast_consensus_score`. 4.16 CPU seconds. Exactness is checked on each run. Timings fluctuate.
