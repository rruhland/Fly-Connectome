# CL580 · Replicated joint transfer without a speed maintenance objective

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/fixed_retest.py) · [Verifier](../../scripts/continual/fixed_retest_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

One new simulated first drop for each combination of role and release. Reverse which sign of mount roll encounters each damping level, and change release, drag, body and sensor context relative to CL578. No prior drop practice enters the motor. After an exactly matched stationary impact, all active controllers see the ball at a public reversal. The .1 m/s effort is a designed normal response. It uses neither a target height nor a rule for conserving the incoming speed. The experiment still supplies the starting pose and survey and uses an encounter clock, lateral feedback and the mask. It does not establish wholly independent skill acquisition.

| Qualifying flights | High .74 | High 1.46 | Shifted .74 | Shifted 1.46 | Total |
|---|---:|---:|---:|---:|---:|
| Fixed effort, regular updates | 13* | 8 | 9 | 9 | 39 |
| Fixed effort, frozen | 14* | 9 | 14* | 9 | 46 |
| Fixed effort, empty inverse | 4 | 3 | 5 | 4 | 16 |
| Speed maintenance | 12 | 8 | 15* | 8 | 43 |
| Aligned stationary | 2 | 3 | 2 | 3 | 10 |

Asterisks denote six-second censoring. The practiced controller gained 23 over empty, 14 without the best start and at least four on each release. Survival improved in each comparison too. The advantage of the practiced joint inverse under fixed effort replicated on all eight starts across CL578 and CL580. This comparison keeps the same table steering and body geometry even in the empty control.

The earlier +10 against frozen became −7. Differences appeared at ticks 152, 138 and 122 on the first three releases and never on the fourth. On the third, adaptation shortened survival from six seconds to 4.18. Stop the online claim. Keep regular and frozen controls. Under load the fixed controller reached 24.84 ms motor p99. Measured peak simulated speed over 50 ms reached 28.6°/s. No physical safety inference.

Use CL524 settings and run `python -m scripts.continual.native_batch fixed_retest 0 1 2 3` then `python -m scripts.continual.fixed_retest_score`. Reported CPU seconds were 470.77.
