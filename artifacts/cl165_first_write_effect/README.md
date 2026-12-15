# CL165 · Replaying the first action changed by accumulated learning

[Plan](PROTOCOL.md) · [Native branches](../../scripts/continual/first_write_effect.py) · [Receipts](results.json)

In each [CL164](../cl164_shadow_errors/README.md) stream, recheck every earlier preparation and strike against the actual player. The frozen, online, wins-only and faults-only observers agree through 35 prior earned arrivals in A and 18 in B. At the first differing strike, wins alone kept the original action and faults alone reproduced the online change. Both arms had already performed the same preparation. Branch at onset, then stop before any different subsequent reply. The shared optical input for the refresh at control six preceded the closest approach or contact in every branch.

| Launch and earned leg | Preparation | Frozen strike | Online strike | Legal frozen → online |
|---|---|---|---|---:|
| 4626, leg 1 | Ordinary | Sweep | Ordinary | 0 → 0 |
| 12087, leg 6 | Sweep | Ordinary | Sweep | 1 → 0 |

Both actions missed 4626 at nominal and both ±1 mm perturbations. On 12087 both touched the ball. The old stroke was legal at nominal and −1 mm, the new one at both shifted heights. Neither was stable across all three. The nominal loss is sensitive to perturbation and is a reason to stop advancing this rule. Two cases cannot establish that learning from errors generally hurts. The archived player was frozen. These branches verify a consequence of changing the action on a shared prefix. They do not assign any subsequent score to an online player. Native reissues and scoring cost 30.16 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.first_write_effect
.venv/bin/python -m pytest -q tests/test_shadow_errors.py
```
