# CL125 · Two persistent failures became reliable with earlier movement

[Plan](PROTOCOL.md) · [Native capture](../../scripts/continual/high_capture.py) · [Teacher](../../scripts/continual/high_window.py) · [Recount](../../scripts/continual/high_window_score.py) · [Results](results.json)

The teacher made the **same 470 candidate strikes** with three preparation budgets. Giving the arm an extra 12 controls (200 ms) converted two of the six failures from [CL120](../cl120_refine/README.md) to returns that held at all nine nearby heights. One came from each panel, 6 and 23. Both already had some way to touch the ball. Neither had any legal choice in the ordinary pool. Another eight controls added no new winning arrival. Pursue 12 with a causal optical cue.

| Any successful action on 18 higher arrivals | Contact | Legal | Legal on all nine |
|---|---:|---:|---:|
| TT2051 | 8 | 3 | 0 |
| CL079 high | 13 | 11 | 2 |
| Teacher ordinary | 11 | 8 | 3 |
| Teacher 12 earlier | 12 | 10 | 7 |
| Teacher 20 earlier | 14 | 10 | 6 |
| Combined ordinary options | 15 | 11 | 3 |
| With 12 earlier | 15 | 13 | 7 |
| With both earlier | 15 | 13 | 7 |

Earlier by 12 added 44 nominal candidate wins and displaced five at matched targets. All-nine changes were +25 and −4. Four previously fragile or unavailable arrivals became reliable, 6 and 16 in CL048, 23 and 35 in CL064. No option touched 0, 18 or 28. Contact without a legal award remained on 26 and 30. These are hindsight totals per arrival. A single player still needs to produce the right motion from its own sensors.

**Reach check.** Each of the 18 opponent certificates has an original contact within the conservative 96.24 mm ball-plus-blade radius of its proposed center. After moving the base 130 mm back and 60 mm down, none remains within that radius at the original point. Only six get that close at any point on the native post-bounce path with that translated center. The certificate concerns one particular posture. All 18 have sampled geometric and estimated speed candidates on the stand. At least one meets an approximate joint travel bound on 17 at normal onset and all 18 earlier. The practice teacher uses the union, split by time relative to the ordinary approach, sampled for clearance and shoulder/elbow diversity. This neither establishes feasibility on every arrival nor rules out alternatives to the sampled movements.

Each history reproduced its event and placement hashes, onset posture and both fixed policies' nominal contacts and awards. Move the ball vertically at the shared −20 cut by quarter-millimeter steps out to ±1 mm. Test nominal, then endpoints after a win, then all remaining shifts if both endpoints win. The cut differs from CL079's later onset perturbations. 2,898 native trajectories, 101.88 CPU seconds to capture and 99.59 to test excluding imports. Timing and future flight are privileged. This measures available motions in simulation, with no learning or live score claim.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# First two commands skip completed shards
.venv/bin/python -m scripts.continual.high_capture
.venv/bin/python -m scripts.continual.high_window
.venv/bin/python -m scripts.continual.high_window_score
.venv/bin/python -m pytest -q tests/test_high_window.py
```
