# CL208 · An unknown ratio from reference to wrist roll

[Protocol](PROTOCOL.md) · [Interface](../../scripts/continual/wrist_scale.py) · [Trials](../../scripts/continual/wrist_scale_trials.py) · [Scorer](../../scripts/continual/wrist_scale_score.py) · [Results](results.json)

A fresh-context review suggested testing posture-dependent wrist calibration. Around −π/4 radians, the simulated physical position equals home plus .75 or 1.25 times the reported displacement. Apply the inverse to both reference and encoder reporting and the forward map to commanded targets, retaining rate and position limits. A lower ratio causes opposite errors on opposite sides of home. The same physical state starts each matched branch. This is a coordinate calibration stress test on the unchanged native actuator. No physical gearbox has been changed.

| True scale | No adjustment | Assume .75 | Assume 1.25 | Shift −.12 rad | Shift +.12 rad |
|---|---:|---:|---:|---:|---:|
| 1 | 15 / 11 | 14 / 13 | 8 / 6 | 8 / 5 | 12 / 11 |
| .75 | 8 / 6 | 15 / 11 | 6 / 3 | 4 / 3 | 7 / 6 |
| 1.25 | 15 / 14 | 8 / 7 | 15 / 11 | 14 / 10 | 8 / 8 |

Each cell shows nominal legal / stable across both additional ±1 mm shifts. Use the first recorded input from 24 different earlier TT2052 launches on the stand. All 24 unchanged results matched CL045. Under the two changed interfaces, correct calibration gained ten and lost three nominal wins against unchanged, totaling 30 vs 23. Stable went from 20 to 22 with six gained and four lost. At 1.25 the correction actually lost three stable wins in aggregate. The complete inverse can restore the original motion yet lose helpful effects of the scale change.

Five inputs had stable solutions on both interfaces with no common solution among the five commands. Advance to [CL209](../cl209_scale_memory/README.md). These are diagnostic possibilities with the true scale provided only to the scorer.

Recount with `PYTHONPATH=.:src .venv/bin/python -m scripts.continual.wrist_scale_score`. Use wrist_scale_trials for regeneration in the CL161 environment. 674 native simulations took 15.76 CPU seconds. Historical onsets and physical limits are fixed. Neither control range nor stress levels are hardware recommendations.
