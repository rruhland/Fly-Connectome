# CL1934 · Learn the value of the movement from the visible outcome

**Kept 89 lifts while reducing abrupt turns, but prior practice explained the advantage.** Updating the values of two available movements online led to more pairs and fewer triples than using the later motor on every drop. Resetting the learner between drops matched the total with fewer turns. The effect cannot be credited to continual improvement.

[![Comparison of second and third lifts and rapid measured turns](choices.png)](choices.png)

## What changed

[Chronological evaluation](../../scripts/continual/chosen_credit_score.py) · [Chart source](../../scripts/continual/chosen_credit_plot.py)

Use [CL1916](../cl1916_recognize_motion/README.md) only for paired practice. Fit mean and half-difference of the [CL1862](../cl1862_arc_balance/README.md) publicly estimated power counts with one ridge regression. Each observed pair contributed at most four times, once for each of two material schedules and two movement histories, with the same effective weight. Use the common observations at the first forecast before an action could differ. Include the body's measured starting posture and online command response, public timing and incoming speed estimates, held ball radius and CL1913 predicted apparent low-speed rebound from completed chosen drops.

On [CL1925](../cl1925_switch_evidence/README.md), retain the prediction for the newer, slightly different late readout. Update both a local intercept and a signed preference for a movement by recursive least squares on the chosen visible count minus the original model prediction. Each action uses only prior chosen histories for the local update and optical memory. The player sees neither contacts nor the alternate action's outcome. Use the archived simulation grade only in a labeled diagnostic. Test records had already been inspected in earlier studies. The cameras were responsive to the two actions. We reuse their films with those exact decisions.

## Paired performance

48 drops each, steady and with hidden changes on drops three and five of each six. Both schedules use the same releases. All policies reached 45 openings. Count 45 mm lifts above 50 mm/s up to expiry. Floor sums each release's minimum over 13 timing shifts.

| Selection | Powers steady / changed | Floor | Pairs | Triples | Rapid measured turns |
|---|---:|---:|---:|---:|---:|
| Rehearsal only | 70 / 70 | 65 / 65 | 25 / 25 | 0 / 0 | 16 / 16 |
| Later motor only | 89 / 89 | 78 / 78 | 31 / 31 | 13 / 13 | 105 / 105 |
| Prior plus previous optical cue | 90 / 86 | 80 / 77 | 35 / 33 | 10 / 8 | 80 / 76 |
| Online values | **89 / 89** | 80 / 80 | 36 / 36 | 8 / 8 | 71 / 71 |
| Latest residual | 90 / 88 | 80 / 80 | 37 / 36 | 8 / 7 | 70 / 70 |
| Wrong attribution | 85 / 84 | 73 / 73 | 31 / 31 | 9 / 8 | 71 / 67 |
| Reset between drops | 89 / 89 | 79 / 79 | 37 / 37 | 7 / 7 | 66 / 66 |
| Update with evaluator counts | 89 / 88 | 80 / 80 | 36 / 36 | 8 / 7 | 71 / 70 |

The optical credit matched 92/96 actual counts, with four one-count errors. On the 48 paired outcomes, it got the correct ordering including ties on 44. Updating only the mean matched the prior's decisions. Without prior values and without exploration, the cold learner picked rehearsal throughout. Omitting the past optical cue but keeping the residual scored 86 / 88. On changed histories the online improvement of three over the optical prior came from two setups, one and two respectively. Omitting either of those two still leaves a gain. But the fully reset prior matched the new total. The online model lowered prediction error for the two actions on changed histories from .664 to .606, while its 50 mm score of 80 trailed the later motor's 82.

On steady histories the measured speed of the online choice was 20.39 / 19.97 °/s for constant and speed-dependent balls. Jerk per speed was 519 / 520 and tail travel .30 / .21°, compared with 535 / 537 and .50 / .42° for the later motor alone at 20.54 / 20.07 °/s. The online choice still made more than four times as many rapid measured turns as rehearsal. It lost two of the latter's pairs. No advancement to hardware or claims of a robust online advantage.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/chosen_credit.py) · [Tests](../../tests/test_chosen_credit.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.chosen_credit_score
.venv/bin/python -m scripts.continual.chosen_credit_plot
.venv/bin/python -m pytest -q tests/test_chosen_credit.py
```
