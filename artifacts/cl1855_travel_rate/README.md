# CL1855 · Quieter movements can spend the second lift

The new controller lost two powered lifts in 72 development replays. It removed 15 rapid measured turns. **Each of the three lost second lifts occurred on a quieter movement.** Compare the [learning signal](../cl1856_pair_survival/README.md) before adopting any of these rates.

## A different input to the joint controller

At the initial camera forecast, undo the ordinary player's .55 rebound extrapolation. Estimate the time to the next return using .62 and add the flight time for a 50 mm rise. Subtract each joint's estimated lag from the first moment of its eight learned response weights, clipped to one to five reads. Divide the remaining upward command travel by this time, with a minimum denominator of 2.5 reads. The new velocity readout mixes this term with the current three-read response estimate, velocity, relative time, opening speed and per-joint offset. It blends with the [landing player](../cl1774_landing_play/README.md). Its old optical feedback, independent limits, brakes and expiry remain. The two flight assumptions are estimates for the weak branch. They are never measured material inputs.

Train on the 79 active weak offers in the earlier [CL1814](../cl1814_rate_message/README.md) practice set. The evaluator selects practice offers and provides consequences. The [fit](../../scripts/continual/travel_rate_fit.py) uses paired parameter perturbations for 32 generations, carries the best three solutions and shrinks the population. These last two ideas come from [Pinneri et al.](https://arxiv.org/abs/2008.06389) and the [iCEM implementation](https://github.com/facebookresearch/mbrl-lib/blob/main/mbrl/planning/trajectory_opt.py) reviewed at file blob 47e5170f. Search applies to shared coefficients offline. No rollout in the actor. [Practice record](fit.json.gz).

The practice objective rose 98.87 → 117.94. The first award count rose 73 → 76, the second fell 5 → 2, and powers tied at 78. The sum of per-offer minima across nominal and ±10 ms rose 68 → 77 and rapid measured turns fell 36 → 1. These improvements warranted checking transfer.

## What an earlier drop taught

Use [CL1820](../cl1820_context_reuse/README.md)'s completed optical speed ratio and Ready match in 14 separate histories on the same 72 known offers. Each lesson here comes from the ordinary trajectory. Use the rates below .69. Reverse uses the other side of this threshold when evidence exists. Erase removes the whole travel-per-time term. Hindsight chooses the new rate only where nominal awards improve.

| Choice | Powers / 50 mm | Reach 1 / 2 / 3 | Minima / robust pairs | Rapid measured / issued | Measured jerk per speed |
|---|---|---|---|---|---|
| Ordinary | 111 / 107 | 67 / 33 / 11 | 103 / 30 | 44 / 39 | 479.72 |
| Prior weak | 109 / 108 | 68 / 30 / 11 | 102 / 27 | 29 / 23 | 479.73 |
| Erase | 110 / 105 | 68 / 31 / 11 | 100 / 28 | 41 / 31 | 484.59 |
| Always | 72 / 69 | 68 / 4 / 0 | 69 / 1 | 18 / 7 | 506.54 |
| Reverse | 91 / 86 | 67 / 19 / 5 | 86 / 16 | 47 / 40 | 495.68 |
| Hindsight | 113 / 108 | 68 / 34 / 11 | 104 / 30 | 43 / 36 | 481.40 |

On weak drops 181323 and 181347 first awarded impact speeds rose from 233 to 267 and 247 to 262 mm/s. Second speeds fell from 226 to 114 and 307 to 201 mm/s. Rises fell 47 → 29 and 55 → 36 mm. On livelier 182003 the second speed turned negative. The one recovered opening on 182008 also came from the lively group. Better context matching alone would still leave both weak losses.

The [screen](../../scripts/continual/travel_rate_score.py) reissued joint commands and recomputed movement and contacts on fixed optical histories, including the original pan and roll. Awards require >50 mm/s upward paddle speed and ≥45 mm rise from contact two before expiry. Minima span 13 timing shifts through ±10 ms, robust pairs require two on every shift. Jerk uses all five axes weighted by active observation intervals. No fourth lift. No transfer claim about new setups, zero-practice skill acquisition or real hardware. CPU 56.46 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/travel_rate.py) · [Tests](../../tests/test_travel_rate.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.travel_rate_fit
.venv/bin/python -m scripts.continual.travel_rate_score
.venv/bin/python -m pytest -q tests/test_travel_rate.py
```
