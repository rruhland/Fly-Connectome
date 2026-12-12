# A stronger late response lost one matched win

On twelve newly assigned [TT1366](../tt1366_spin_games/README.md) starts the [stronger response](../tt1542_committed_exit/README.md) produced **no matched save**. On the first identical opportunity in each of eleven games it kept two wins, lost one, and left eight faults unresolved. Keep the ordinary player.

| Native complete games | Ordinary | Changed |
|---|---:|---:|
| Scores | 2, 1, 1, 2, 4, 3, 5, 2, 4, 1, 2, 2 | 2, 1, 1, 2, 4, 3, 5, 5, 2, 1, 2, 2 |
| Median, immediate losses | 2, 0 | 2, 0 |
| Total returns | 29 | 30 |
| Physical opponent replies | 29/29 | 29/30 |
| Arm on all follow-ups | 17/29 | 17/29 |
| Multiple changes at receive line | 12/22 | 12/22 |
| Consecutive multiple changes | 5/11 | 5/10 |
| Opposite wings | 5/11 | 7/13 |
| Lateral, height, pace changes | 7/14, 12/20, 9/16 | 9/16, 10/18, 10/16 |
| Angle and depth changes | 2/6, 8/16 | 4/8, 6/13 |
| Special brush, ordinary, fallback deliveries | 20, 8, 1 | 22, 7, 0 |
| Controls reissued | 4,433 | 4,537 |

The gain of one overall came from different continuations. On slot 7 the opponent missed after four legal arm returns. The next serve added zero, then one more successful arm shot brought the count to five. The ordinary player had two returns there. On slot 8 the correction cut four to two. [TT1545](../tt1545_deep_defense/receipt.json.gz) reissued the miss on 8721 with the unchanged [TT1520 extra opponent search](../../scripts/experimental/tt1520_low_defense.py). Its additional search found 20 native outward bounces, accepted none, and still answered only three of four.

Both roles started with identical TT994 experience and carried memory separately. The correction used 1.6 times the bounded TT1001 coefficient with normal command clipping, only after an earlier legal return within the point. It withheld credit for the displaced movement. No other training change. Both roles reconstructed public commands and independently reissued the entire native tape. The opponent response and matched gains missed the gate. These are development games only.

[Results](summary.json) · [Protocol](protocol.json) · [Runner](../../scripts/experimental/tt1543_late_response.py) · [All bounce changes](../tt1544_bounce_pressure/README.md)

Use a clean copy with the assigned protocol and inputs, before generated role files and replay. Keep the assigned deck unchanged.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1
m=scripts.experimental.tt1543_late_response
for role in prior fixed
do
    .venv/bin/python -m "$m" run "$role" 0
    .venv/bin/python -m "$m" witness "$role"
done
.venv/bin/python -m "$m" report
```
