# More varied left-wing replies from a different bounce depth

The depth-prioritized shortlist added two certified left-wing flights on four historical prefixes left unchanged by TT1720. Both new flights retained their original number of large fixed-line changes, passed the all-bounce multiple-change test and travelled faster through y = −1.10 m. The original and changed opponents physically answered all four earned shots. The unchanged 12319 and 2871 pairs retained their original physical events and replies. [TT1721 summary](summary.json) · [Paired native receipts](paired.json.gz)

| Matched case | Timed left x and stock route | Forward pace at y = −1.10 m | Fixed-line large changes | Near bounce to y = −1.40 m | Interval between far strikes |
|---|---|---|---|---|---|
| 7204 / 1 | −0.4048 m, route 4478 | 3.390 → 3.592 m/s | 2 → 2 | 309 → 288 ms | 1.710 → 1.710 s |
| 10825 / 2 | −0.4072 m, route 7328 | 2.200 → 2.604 m/s | 3 → 3 | 310 → 175 ms | 1.425 → 1.494 s |

The four added searches used the original TT1365 physics and distinct lateral and pace proposal guides. The coarse rank only shortlisted proposals whose estimated first bounce differed by at least 20 cm in depth from the previous bounce. The native admission still required a signed TT1225 patch, at least two large changes on both forecasts, pace within 0.02 m/s of the original or faster, and an extra far stroke interval at most 80 ms. The actual reissued flights passed the same bounds after a matched earned shot. The 10825 ball's actual bounce-depth change increased from 0.277 m to 0.513 m. The 7204 depth change remained large at 0.297 m. [Depth protocol](depth-protocol.json) · [Runner](../../scripts/experimental/tt1721_depth_priority.py)

TT1722 ran the exact same proposal guides on the two successful prefixes with TT1365's ordinary coarse rank. The new 7204 motion reproduced the same powered strike, landing, events and pre-impact trajectory. On 10825 it retained the ordinary stroke and generated no certified replacement under the joint gate. The altered proposal guide was sufficient for the 7204 improvement. The depth shortlist made the difference on the tested 10825 prefix. This comparison conditions on the two earlier successes. [Same-guide protocol](../tt1722_same_guides/same-guides-protocol.json) · [Same-guide receipts](../tt1722_same_guides/paired.json.gz)

Together with the TT1720 success on 3584, three distinct archived shots now demonstrate added signed left-wing coverage at preserved or higher pace and preserved measured variation. Their pace gains are relative to each matched incumbent. Whole-rally play, fresh coverage and the population 99% reply criterion remain unmeasured. The arm held its references after each original earned shot. [TT1720 result](../tt1720_fast_left/README.md)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1721_depth_priority
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1722_same_guides
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1720_fast_left.py
```
