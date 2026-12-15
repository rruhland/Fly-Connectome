# CL135 · Use the alternative stroke only after preparing for it

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/prepared_only.py) · [Reconstruction](../../scripts/continual/prepared_only_score.py) · [Results](results.json)

**Compared with the original arm, the restricted movement saved seven shots at first divergence and displaced none.** It kept six extra returns in the first panel and eight in the second. Compared with CL133 central, it lost two direct wins in the first panel and gained two in the second. Both rosters are development data. The [CL134](../cl134_high_transfer/README.md) losses suggested this control.

| Prior roster | TT2051 | CL133 central | Restricted | Median | Zeros | Shallow earned | Deep earned | Opponent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL133 | 22 | 32 | 28 | 1.5 | 1 | 8/22 | 5/6 | 28/28 |
| CL134 | 24 | 30 | 32 | 1 | 2 | 10/23 | 7/8 | 31/32 |

The first three numeric columns are total legal arm shots over 16 complete games each. The remaining columns describe the restricted player. Keep the same early camera cue and first movement as CL133 central. At normal onset also require that preparation was active on the preceding tick before using the high motor. Thus openings and unprepared movements stay with TT2051. This is a frozen controller with no deployment teacher. All games used the same native TT2260 opponent, public camera tracks from two external views and original untwisted 92 mm stand assembly.

There were six and five starts with differing commands. The preparation and the stroke could both matter. On CL134 three extra returns came after the 4493 miss and continuation. Excluding that start still leaves five extra. First panel, 26 first choices and two index-two replies with one arc fallback. Second, all 31 first choices. Multiple changes were 9/19 and 12/19 legal, spin changes 7/14 and 9/20. The inherited by_twist field denotes four groups of games, all at zero twist. No new opponent reliability, stand reach or online qualification claim.

Reissued all 32 new games independently. Verified 1,393 and 1,447 active commands plus 83 and 67 early commands. Eight and six high strokes. The first attempt to score while games were in flight stopped on a missing replay file. Scored after all eight groups completed. CPU seconds for new games 95.21 and 100.55 plus 61.89 and 59.38 for replay. Both stock comparisons passed the rule for [one disjoint test](../cl136_prepared_fresh/PROTOCOL.md).

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.prepared_only play
.venv/bin/python -m scripts.continual.prepared_only replay
.venv/bin/python -m scripts.continual.prepared_only_score
.venv/bin/python -m pytest -q tests/test_prepared_only.py
```
