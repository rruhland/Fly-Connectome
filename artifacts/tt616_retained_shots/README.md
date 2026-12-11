# Did experience on the fresh panel change earlier returns?

The 145 additional outcomes changed commands but flipped **zero of 43** earlier legal/fault labels. The frozen checkpoint entering TT615 kept 34/43 and the checkpoint leaving it kept exactly the same 34. This passes the limited retention test. It also shows that the weight changes failed to rescue any of the other nine. Whole-game retention and long-term transfer remain open.

| Earlier TT613 arrivals | Originally played | Before TT615 | After TT615 | Equal weights |
|---|---:|---:|---:|---:|
| First, all 24 | 19 | 19 | 19 | 19 |
| Second when offered, 19 | 14 | 15 | 15 | 13 |

For each of the first two actual offers on each historical TT613 carried streak, replay the original physical approach and regenerate the onset from the public camera and body stream. Use the [short live grader](../tt610_fast_practice/README.md), retaining the same TT553 action and onset computation. Replay of the original memory matched every legal/fault result and the checked controls up to contact or the grading limit. Holding each endpoint fixed, the median across arrivals of the largest absolute change on a common signed command was 0.083. Replay cost 172.7 CPU seconds including prefixes. The second shots here share the archived approach even when a new controller would have produced a different first shot.

The initial three workers stopped at their second launch because the opponent context still contained a previous launch. We retained the first three results and ran the unchanged trial body with a separate TT478 context per launch.

[Protocol](protocol.json) · [Results](summary.json) · [Harness](../../scripts/experimental/tt616_retained_shots.py) · [Launch isolation](../../scripts/experimental/tt616_isolated.py) · [Audit](../../scripts/experimental/tt616_report.py)

```bash
for k in 0 1 2; do python -m scripts.experimental.tt616_isolated "$k" & done
wait
python -m scripts.experimental.tt616_report
```
