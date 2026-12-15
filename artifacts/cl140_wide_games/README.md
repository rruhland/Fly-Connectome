# CL140 · A modest reduction in immediate losses on two new panels

[Plan](PROTOCOL.md) · [Runner](../../scripts/continual/wide_games.py) · [Auditor](../../scripts/continual/wide_games_score.py) · [Panel one](panel-0/results.json) · [Panel two](panel-1/results.json)

**The signed turn saved one opening per panel without losing another.** Keep it as a comparison for studying aiming. The second set still lost six starts immediately. Median performance against TT2260 remained one on all four runs.

| Fresh starts | Total | Median | Immediate losses | Deep earned | Shallow earned | Replies |
|---|---:|---:|---:|---:|---:|---:|
| A, original | 23 | 1 | 2/16 | 5/5 | 4/18 | 23/23 |
| A, turn | 27 | 1 | 1/16 | 4/6 | 8/21 | 27/27 |
| B, original | 13 | 1 | 7/16 | 3/4 | 1/9 | 13/13 |
| B, turn | 15 | 1 | 6/16 | 4/4 | 1/11 | 15/15 |

Both policies used two external camera tracks and public body signals, 92 mm original stand grip and direct TT2051 control. The modified player applied [CL139](../cl139_wide_opening/README.md) at normal onset, including earned replies. A trial with |forecast x| above .25 m received +.06 rad times its sign on the wrist-roll target. No writes. The passive wrist image does not affect this behavior. The second allocation followed the first panel's registered continuation rule.

On panel A, 12 of 16 starts differed. Immediate 11827 and later stroke 14905 changed from loss to legal at first divergence. Both players kept the first changed stroke on 4947, where the new arm lost one downstream return, and on 5949, where it gained three. Panel B had eight changed starts and one opening save on 6290, producing two extra returns. Later outcomes depend on the new deliveries. There were no direct losses. Original and modified players each had two unusable feeds on A and one on B. All games ended with arm failures.

Every opponent reply used its first choice with no recorded fallback. The changed player returned 7/16 and 1/8 multiple changes, 4/7 and 0/1 successive multiple changes and 6/12 and 2/5 spin changes. Of 42 replies there were six arcs and eleven depth changes. This small sample cannot establish 99% reliability or certify reachable breadth on the stand.

All 64 native games were recounted with every movement reconstructed. Independently reissued all 32 modified-player games. Original and changed active command counts 1,261 / 1,419 and 1,023 / 1,112. Total 433.25 worker CPU seconds including reissue. Both panels passed the candidate rule. The inherited by_twist field is a four-way launch partition on the neutral attachment.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# The two allocations already exist. Completed games and replays are skipped.
for panel in 0 1; do
    .venv/bin/python -m scripts.continual.wide_games play "$panel"
    .venv/bin/python -m scripts.continual.wide_games_score "$panel"
done
.venv/bin/python -m pytest -q tests/test_wide_games.py
```
