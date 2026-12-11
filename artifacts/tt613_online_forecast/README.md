# Online feedback for overlapping forecasts

**Advance to a fresh transfer test.** On the historical TT583 roster, carrying confidence across streaks increased the median by one and more than doubled total returns relative to TT553. A few long games account for much of the gain. Five immediate failures remain.

| Policy | Median | Total | Immediate faults | Best |
|---|---:|---:|---:|---:|
| Archived TT553 | 2 | 69 | 8 | 10 |
| Equal-weight TT612 throughout | 1.5 | 79 | 5 | 14 |
| Update, reset at fresh start | 1.5 | 70 | 5 | 13 |
| Update and carry | 3 | 146 | 5 | 28 |

Each incoming ball triggers [TT612](../tt612_overlap/README.md) feedback. For each of five joints the learner keeps five bounded log weights, one per forecast age. At each tick it measures how closely each available forecast supports the signed command issued compared with its peers. When the referee awards a return or marks an arm failure it multiplies the mean support over the stroke by the difference between actual reward and the smoothed running success rate. The result changes the relative influence of old and new forecasts on future commands. This measures agreement, which can favor conservative predictions even when another action would do better.

The stream audit reproduced 146 positive and 24 negative updates, with each memory hash checked before use. The physically reactive opponent answered 145/146 legal shots. All 24 opening fingerprints match across arms. Carry was longer on 13 and shorter on seven than stock, longer on ten and shorter on five than reset. Carry used 198.8 CPU seconds. The 25 and 28 streaks reproduced independently with 2,414 and 2,690 signed native controls and clear geometry. Neither qualifies for 100.

[Registration](protocol.json) · [Results](summary.json) · [25](witness-01.json.gz) · [28](witness-18.json.gz) · [Controller](../../scripts/experimental/tt613_online_forecast.py) · [Audit](../../scripts/experimental/tt613_report.py)

Run from the repo root with PYTHONPATH=.:src, MUJOCO_GL=egl and one BLAS, OMP and LP thread per worker. Preserve the protocol and upstream files. The run commands resume existing receipts.

```bash
for role in carry reset frozen; do python -m scripts.experimental.tt613_online_forecast "$role" & done
wait
python -m scripts.experimental.tt613_report
for i in 1 18; do python -m scripts.experimental.tt613_witness "$i"; done
```
