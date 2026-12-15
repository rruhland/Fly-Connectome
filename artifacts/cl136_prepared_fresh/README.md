# CL136 · Only one change on the unseen games

[Plan](PROTOCOL.md) · [Allocation](../tt2407_cl136_roster/allocation.json) · [Native games](../../scripts/continual/prepared_fresh.py) · [Scorer](../../scripts/continual/prepared_fresh_score.py) · [Results](results.json)

**Stop this branch of stroke selection.** The [CL135](../cl135_prepared_only/README.md) change was beneficial once and never displaced a win on these 16 new starts. The rule required two saves. The median moved from 1.5 to 2 through one extra return on launch 7123. The arm began moving 11 ticks earlier, contacted a previously missed ball and returned it legally. There were no other action differences. This narrow benefit cannot address the five immediate failures.

| Player | Total | Median | Zeros | High earned | Shallow earned | Deep earned | Opponent |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT2051 | 22 | 1.5 | 5 | 2/9 | 4/14 | 7/8 | 22/22 |
| Prepared only | 23 | 2 | 5 | 3/9 | 5/15 | 7/8 | 23/23 |

All opponent replies were first choices, with seven depth, three arc and thirteen regular for the changed player. No recorded fallback. The player returned 7/17 with multiple changes, 3/7 with successive multiple changes and 9/13 spin changes. Both players had one unusable initial delivery on 12291. They resumed on 9409 at zero. The first test assumed the allocated card always equaled the first playable one. It now verifies both against the full stream. No games were excluded. All 32 ended at arm faults. No reserve or opponent miss supplied a point. Stand reach and broad opponent reliability remain open.

The two frozen players used the original 92 mm stand assembly with two external cameras, public body inputs and no online updates. Checked 1,202 and 1,222 active commands and 11 preparation commands, with independent native replay of the 16 changed-player games. CPU seconds 79.07 / 74.91 plus 50.09 replay. The launch allocator checked 2,928 earlier records. Keep the existing TT2051 reference and preserve the earlier studies as evidence about early movement.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Existing allocation is pinned. Completed games and replays are skipped.
.venv/bin/python -m scripts.continual.prepared_fresh play
.venv/bin/python -m scripts.continual.prepared_fresh replay
.venv/bin/python -m scripts.continual.prepared_fresh_score
.venv/bin/python -m pytest -q tests/test_prepared_fresh.py
```
