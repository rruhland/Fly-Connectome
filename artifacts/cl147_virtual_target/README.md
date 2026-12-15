# CL147 · Changing the intended interception point recovered no stable missed shot

[Protocol](PROTOCOL.md) · [Movements](../../scripts/continual/virtual_target.py) · [Recount](../../scripts/continual/virtual_score.py) · [Results](results.json)

The same trained motor received 27 combinations of intended position, including the unchanged one. The physical ball, starting posture and trigger stayed fixed. A hindsight choice reached 11 of the 47 balls the original player missed completely. Three became legal, **none** survived both 1 mm height changes. Of 34 higher missed shots only one became legal. Stop this representation for recovering misses.

| Prior roster | Contact | Legal | Stable | New touches on misses | New legal on misses | New stable on misses |
|---|---:|---:|---:|---:|---:|---:|
| 67 earlier | 36 → 42 | 27 → 37 | 20 → 34 | 6 | 2 | 0 |
| 36 CL140 | 20 → 25 | 13 → 19 | 11 → 16 | 5 | 1 | 0 |

Every additional stable opportunity came on a ball the original player already touched. The best single fixed target offset in both sets was +120 mm depth and +80 mm height. It gained four legal returns in each and displaced one and three. The union counts include a different best choice on each shot. The earlier observations influenced the choice of action family. No learner or fresh games in this comparison.

The 4,105 native branches took 89.15 worker CPU seconds. Each unchanged action reproduced CL144 movement, approach and all three legality labels exactly. Nonzero alternatives were tested at the two endpoints only after a nominal win. Use the saved tested mask when inspecting individual perturbations.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.virtual_target
.venv/bin/python -m scripts.continual.virtual_score
.venv/bin/python -m pytest -q tests/test_virtual_target.py
```
