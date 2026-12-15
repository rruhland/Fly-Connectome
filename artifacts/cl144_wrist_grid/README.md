# CL144 · Steering and contact are separate constraints

[Protocol](PROTOCOL.md) · [Native movements](../../scripts/continual/wrist_grid.py) · [Recount](../../scripts/continual/wrist_grid_score.py) · [Results and optical estimates](results.json)

Across all 80 opening shots a perfect choice from 15 wrist commands could make 75 legal, vs 63 stock and 69 with the fixed CL139 rule. Roll alone could make 73. **No choice restored a single missed contact on 103 earned shots.** On those arrivals the joint set could save three more contacted shots than CL139, two in the first roster and only one in the second. Keep the investigation of wrist action learning focused on openings.

| Original inputs | Stock | CL139 | Any roll | Any flex | Any pair | Stock stable | CL139 stable | Pair stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier first 48 | 40 | 44 | 46 | 43 | 47 | 31 | 36 | 40 |
| Earlier earned 67 | 27 | 28 | 28 | 30 | 30 | 20 | 22 | 27 |
| CL140 first 32 | 23 | 25 | 27 | 24 | 28 | 19 | 22 | 26 |
| CL140 earned 36 | 13 | 14 | 15 | 14 | 15 | 11 | 12 | 14 |

Stable requires the same movement to be legal at nominal height and both 1 mm perturbations. These are retrospective ceilings with unrestricted evaluator choice on fixed opportunities. The additional earlier continuation serve was legal and stable under stock. All 184 nominal decisions reproduced original contact and legality. All 116 earlier stock and signed turns reproduced CL139 commands and labels. The trials cost 148.61 worker CPU seconds for 8,280 native branches.

## Measuring a stroke after the fact

The fifth outgoing camera estimate from actual games preserved 104/104 legal readings. It covered 10/17 and 11/16 contacted faults, losing one reading from the earlier roster. On the common 78 and 47 visible departures, lateral 90th percentile absolute errors fell from 42 and 45 mm to 17 and 15 mm. Depth errors fell from 361 and 408 mm to 23 mm on both. This uses [CL143](../cl143_exit_signal/README.md) unrestricted flight estimates as an evaluator. A missing track still carries no direction. These packets can inform later choices only.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.wrist_grid
.venv/bin/python -m scripts.continual.wrist_grid_score
.venv/bin/python -m pytest -q tests/test_wrist_grid.py
```
