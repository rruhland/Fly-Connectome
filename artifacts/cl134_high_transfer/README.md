# CL134 · Fresh full games separate preparation from the stroke

[Plan](PROTOCOL.md) · [Allocation](../tt2406_cl134_roster/allocation.json) · [Player](../../scripts/continual/high_transfer.py) · [Scorer](../../scripts/continual/high_transfer_score.py) · [Results](results.json)

**Starting the stroke earlier saved three shots again. The complete change failed its adoption rule.** The unchanged [CL133](../cl133_live_high/README.md) players each completed the same 16 new starts against native TT2260. The allocation checked 2,927 prior records. All players were frozen and used the same two external camera tracks and original 92 mm grip. No online learning or qualification claim.

| Player | Total | Median | Immediate failures | High earned | Shallow earned | Deep earned | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT2051 | 24 | 1 | 2 | 2/11 | 3/16 | 6/7 | 23/24 |
| High motor | 25 | 1 | 2 | 1/11 | 4/16 | 6/8 | 24/25 |
| High with central preparation | 30 | 1 | 2 | 5/12 | 9/21 | 6/8 | 29/30 |

At the first changed command vs the high motor, preparation gained launches 14254, 5231 and 12027 and displaced none. It gained five total returns. Compared with TT2051, the combination gained four and displaced two. Both losses occurred with zero early commands, on 6722 and 10723. One was deep. Later opponent deliveries can change after an action. Earned rates reflect these changing opportunities. The prepared arm returned 10/17 multiple changes and 8/19 spin changes. Of 29 replies, all were first choices, with six arcs, seven depth changes and sixteen regular. Reach and coverage remain open.

Each player failed immediately on 12320 and 9031. Each had one unusable feed and one opponent miss. On 4493 all three opened with the same legal edge shot. The opponent missed. Each resumed with one point on continuation 12974, then scored a second on the next legal return. All 48 games ended in arm faults. The miss counts against the 99% reply target. It preceded any policy difference.

Checked 1,312 / 1,303 / 1,391 active commands plus 67 preparation commands on six shots. Reissued the two modified arms independently and checked the original commands against TT2051. Worker CPU seconds for games 91.17 / 93.56 / 104.24 and reissue 62.35 / 58.42.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Use the reserved deck. high_deck refuses to overwrite it.
.venv/bin/python -m scripts.continual.high_transfer play
.venv/bin/python -m scripts.continual.high_transfer replay
.venv/bin/python -m scripts.continual.high_transfer_score
.venv/bin/python -m pytest -q tests/test_high_transfer.py
```
