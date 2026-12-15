# CL130 · Practice improves aim, continued updates replace some previous wins

[Plan](PROTOCOL.md) · [Recount](../../scripts/continual/goal_acquisition.py) · [Results](results.json) · [Controller](../cl129_goal_response/README.md)

**Aiming improved steadily with exploratory experience.** Train with one action and one requested half per arrival, then score both goals without writing. Each cell averages both directions and 32 schedules on the same fixed inputs. Disjoint launch groups separate practice and each evaluation roster.

| Earlier opportunities | Later target / legal of 55 | Rapid target / legal of 61 |
|---|---:|---:|
| 0 | 15 / 30 | 19 / 38 |
| 5 | 15.94 / 26.73 | 18.81 / 29.81 |
| 15 | 17.78 / 28.67 | 21.69 / 33.42 |
| 30 | 19.77 / 30.59 | 24.66 / 36.14 |
| 60 | 20.27 / 30.59 | 26.78 / 36.95 |
| 87 | 21.75 / 30.67 | 28.06 / 36.80 |
| 87, legal writes only | 17.16 / 21.19 | 20.53 / 22.53 |
| 87, illegal writes only | 15 / 30 | 19 / 38 |
| 87, shuffled outcomes | 11.98 / 23.50 | 13.22 / 26.17 |
| 87, no camera features for choice | 16.53 / 28.14 | 21.94 / 34.25 |
| Simple signed wrist rule | 18.50 / 29 | 26 / 35.50 |

The full fit gained at least 1.77 and 1.27 targets vs the simple rule even after omitting the most favorable evaluation launch (rounded). The full feedback version beats both single-outcome ablations. Legal writes let the arm infer direction, while illegal writes make risky actions less attractive. Illegal-only leaves side ambiguous. **The combined practice rule failed** on rapid shots because legality fell by 1.20 against a permitted loss of one. Early practice also hurts legality. These results measure the benefit of using both kinds of observation during practice, with no evidence that taking more risks on hardware is warranted.

## Online and frozen on the same switches

Start with five exploratory observations. Then request the opposite half, original half and opposite half on successive blocks of one roster. On later inputs, continued updates got 17.58 target vs 15.94 frozen, 28.72 legal vs 26.73. On rapid inputs, 23.25 vs 18.81 target and 35.17 vs 29.81 legal. Only rapid passed the two extra targets rule. Full practice scored 21.27 vs 21.75 and 28.48 vs 28.06. Every online and frozen decision after 87 matched CL129.

## Original-goal retention at unchanged inputs

Use the *other* roster for read-only original-goal probes. After 87 prior observations, the means below compare exactly the same shots across memory updates. Survival pools previously successful targets across orders.

| Active stream → probe | Before | After opposite | After original | After second switch | Gained / lost | Previous target wins kept |
|---|---:|---:|---:|---:|---:|---:|
| Later → rapid | 28.06 | 28.52 | 28.22 | 28.52 | 2.64 / 2.19 | 92.20% |
| Rapid → later | 21.75 | 22.20 | 21.75 | 21.44 | 1.88 / 2.19 | 89.94% |

Legal counts rose slightly on both. The second direction narrowly missed the preset 90% survival requirement. At five prior observations aggregate target counts increased in both directions but only 75.66% and 72.06% of earlier wins survived. The per-input losses and gains are in the results, in probe order for each goal. All probes are offline and never enter any update. Neither task changes the next incoming shot. This does not measure completed games or preservation of a separate skill like bouncing. Scoring took 1.37 CPU seconds after imports.

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.goal_acquisition
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_goal_acquisition.py
```
