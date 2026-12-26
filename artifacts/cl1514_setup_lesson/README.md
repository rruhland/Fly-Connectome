# CL1514 · The long camera intervals may be delivery jitter

**Keep exposure timing separate from the host clock in simulations.** The public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) marks moved almost the same distance across a 48 ms interval as across its 32 ms neighbors. In the archived simulations they moved about 1.5 times as far. The original side camera timing is unknown. This is a new simulation stress case, with no change to the player, launcher, limits or permission to move.

## What the recordings say

[Exploratory protocol](CADENCE.md) · [Reader](../../scripts/continual/setup_lesson_cadence.py) · [Windows and scores](cadence.json.gz)

Of 217 consecutive side frame intervals in eight activations, 198 were within 1 ms of 32 and 19 within 1 ms of 48. **All 11 observed distances from one long interval to the next within an activation were 12 or 13 frames.** In [CL1442](../cl1442_renew_motion/README.md) the corresponding counts were 9/108 on the original surfaces and 10/124 on the livelier ones. Those simulations randomly insert a longer interval and sample exposures at the resulting times. The two surface panels reuse releases.

For each four-frame block spanning 32, 48, 32 ms compare the central vertical movement against the mean of the two outside movements. Under constant acceleration the center should travel that mean if the exposures are equally spaced, and 1.5 times it if the central interval really is longer. Keep moving cases with the two outside steps in the same direction and their mean magnitude ≥.4 held ball radii. Errors are mean absolute differences in those radii. Timing labels do not enter this filter.

| Side marks relative to moving face | Moving / readable | Median ratio | Stamped error | Equal error | Equal better |
|---|---:|---:|---:|---:|---:|
| Desk 65 | 8 / 16 | .952 | .719 | .215 | 7 |
| Original simulation | 24 / 104 | 1.532 | .233 | .680 | 3 |
| Livelier simulation | 35 / 119 | 1.551 | .178 | .717 | 2 |

All 16 readable Desk windows gave .553 stamped vs .306 equal. Seven moving cases were in the first four activations and one in the last four. The first four averaged .723 vs .222, the last moving window .693 vs .163. There was just one moving horizontal case. Adding approximate blade lift at each frame stamp less 40 ms from already available encoder readings gave .706 vs .222 vertically. In simulation using original vertical ball coordinates gave .177 vs .607 and .194 vs .716. As a positive control, marking an ordinary 32 ms interval as long made the 56 moving Desk controls worse, .712 instead of .348. Phase changes, blur, occlusion, moving references and flat spots in the detector can violate the interpolation assumptions. This cannot identify exposure age, the reason for the spacing or wrist timing.

## Can the learner discover the clock?

[Protocol](LEARN.md) · [Online comparison](../../scripts/continual/setup_lesson_learn.py) · [Decisions](learn.json)

Vote for the smaller error after each completed moving interval with long center. Use only previous activations, with ties going to host stamps. At activation and after two observations following the first visible low, forecast the second later image from the last two marks under gravity. Use actual stamp differences or one thirtieth of a second per frame, keeping receipt times fixed. This is a separate follow-up to the failed calibration below.

On Desk 65 the first attempt used host stamps. All seven subsequent choices used equal spacing, also when only blocks with four reconstructed points taught the clock. Later falling error fell .619 → .439 radii, seven improved. Later rising error fell .582 → .416, four improved and three worsened. Always using equal spacing matched later forecasts and won on the first descent, .637 vs 1.023. Mean later time error to the next visible low fell 30.41 → 26.23 ms but increased on four of seven, losing the gain without attempt 52. These are retrospective, relative image targets with unknown contact time. A simpler phase mean already gave .234 on falling marks.

On the nominal simulations the learner retained host stamps on 26/28 and 28/28 later decisions. On newly rendered pairs with identical host times it selected correctly on the second drop in only **one of four uniform** and three of four stamp-locked rooms. Three uniform rooms had tied evidence by this deadline. Reject automatic selection. A useful next diagnostic needs motion before the drop.

## Intervention during active play

[Registered comparison](ACTIVE.md) · [Generator](../../scripts/continual/setup_lesson_play.py) · [Checks](../../scripts/continual/setup_lesson_play_score.py) · [Scores](active.json)

Use the same practiced CL1442 online motor in four original development rooms with the first two releases and a subsequent held case in each. Periodic host stamps in both conditions. Change only whether side exposure follows the stamp or advances at 33.28 ms, with offsets within ±7.68 ms. Both alternate long host gaps after 12 and 13 frames. Keep sensor age settings, wrist clock, delivery and activation logic. All 619 common side frame stamps and read assignments matched. Branches can terminate at different times. Each condition updates from its own history.

Every release changed at least one issued command. Both schedules activated on eight releases, zero of four holds. The consecutive powered runs after free contact were **1, 0, 0, 0, 0, 1, 2, 2** on both, three hits on opening offers and three on repeats. No gains or displacements. Require upward speed over 50 mm/s and rise at least 45 mm. On 142011 uniform exposure advanced activation by 33 ms, leaving 77 vs 43 ms to first contact. Both missed the next. On 142029 it added a fourth contact at 995 ms with a 43 mm rise. The later hold 142036 began a count away in each pitch reference between branches and neither changed that target during the hold.

Across the 75 equally timed readings per release, issued reversals above 3°/s increased 88 → 100 and measured reversals 51 → 60, all five axes. Median active RMS speed went 27.77 → 27.08°/s issued and 16.96 → 16.00 measured. Jerk per speed changed 705 → 691 and 517 → 539 respectively. These schedules test sensitivity. They provide no test of a changed controller or improvement due to learning.

## Why the first approach failed

[Original protocol](PROTOCOL.md) · [Optical estimate](../../scripts/continual/setup_lesson.py) · [Replay](../../scripts/continual/setup_lesson_score.py) · [Results](results.json.gz)

Correcting apparent curvature by velocity correctly ordered injected ±2 ms/radius shifts on both archived panels in every room. On Desk, fitting one shared clock and scale reduced later descent error from .619 to .254 radii, beating pooled scale .443 but losing to separate scale .237. Rising error increased from .582 to .720, losing two forecasts within .5 radii and saving none. Timing to the next low worsened 30.41 → 34.33 ms. All 16 image targets and eight visible lows were available. On nominal simulations each panel supplied 29 falling, 31 rising and 25 or 21 timing targets from 32 releases and four holds. Later simulated collision error rose 7.30 → 14.68 ms original and 9.63 → 31.71 livelier. Stop the correction. Cadence diagnostics above are subsequent hypotheses on these same recordings.

## Replay

From the repository root with the pinned Desk object. Cached checks need no simulator. The first two commands also support initial generation with `--record` when their outputs are absent. For a fresh active simulation insert `python -m scripts.continual.setup_lesson_play` before active scoring in a checkout without the generated active files, with the existing simulation environment and Node.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -m scripts.continual.setup_lesson_score
.venv/bin/python -m scripts.continual.setup_lesson_cadence
.venv/bin/python -m scripts.continual.setup_lesson_play_score
.venv/bin/python -m scripts.continual.setup_lesson_learn
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_setup_lesson.py
```

Generation 116.11 CPU seconds including child processes, first scoring runs 2.74, cached repeats 3.66, 14 [tests](../../tests/test_setup_lesson.py) 1.53. Approximately 124 CPU seconds excluding exploration and development checks. No hardware or sealed evaluation.
