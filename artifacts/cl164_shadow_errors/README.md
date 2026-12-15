# CL164 · Prior experience helped forecast a new shot more than continued updates

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/shadow_errors.py) · [Retention trials](../../scripts/continual/retained_pan.py) · [Scores](results.json)

The observer follows the [CL163 sweep player](../cl163_pan_games/README.md). It reads public strokes and eligible optical outcomes in case then game order. It writes only on ordinary earned shots with no arc or pan movement and complete measurements. There were 29 eligible of 40 on A and 15 of 25 on B. The two panels start with separate copies of the same model. Each cell is mean error in mm at early cue / strike trigger against the observed signed optical offset.

| Estimator | A | B |
|---|---:|---:|
| Assume no gap | 67.1 / 67.1 | 76.8 / 76.8 |
| Nearest practice | 44.1 / 46.5 | 46.1 / 47.7 |
| Height only | 52.3 / 54.8 | 40.8 / 39.6 |
| Frozen after 103 practice strokes | **30.3 / 33.5** | 33.1 / 31.9 |
| Cold online | 54.1 / 59.1 | 55.3 / 59.4 |
| Practiced plus updates | 32.5 / 36.0 | 32.4 / 31.4 |
| Update on wins | 31.7 / 34.1 | 32.2 / 31.6 |
| Update on faults | 31.1 / 36.0 | 33.2 / 31.7 |
| Reset to practice per launch | 30.7 / 33.4 | 33.0 / 32.0 |

On the first five eligible shots, cold onset errors were 116.0 and 77.8 mm. With prior experience and ongoing writes they were 55.4 and 32.0 mm. The cold observer later improved to 47.3 and 50.2 mm. The experienced one reached 31.9 and 31.1. Different subsets of arrivals need not have identical difficulty.

**Stop this update rule.** In 42 next-eligible comparisons of writing vs skipping, none changed the immediate decision. At onset, writes from wins helped 8 of 20 and 3 of 6, averaging .03 and .03 mm improvement. Faults helped 3 of 8 and 3 of 8, averaging −.12 and +.002 mm. Accumulating the changes did affect one later choice on each panel. On 52 previous CL156 probes reissued from the same cut with all four relevant pan and reference combinations, the online observer lost one previous award after A and kept all 31 after B. Training did not use these probe outcomes.

The observer followed the frozen policy's subsequent history even after disagreement. This measures prediction, not the score in an alternative game. [CL165](../cl165_first_write_effect/README.md) checks the first real divergence. Retention outcomes cost 11.56 CPU seconds and observer review 5.30.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native probe regeneration changes timing metadata
# .venv/bin/python -m scripts.continual.retained_pan
.venv/bin/python -m scripts.continual.shadow_errors
.venv/bin/python -m pytest -q tests/test_shadow_errors.py
```
