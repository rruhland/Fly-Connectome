# CL444 · Adjusting from the preceding approach improved height but lost to simple effort

[Protocol](PROTOCOL.md) · [Update](../../scripts/continual/repeat_gain.py) · [Trial](../../scripts/continual/repeat_gain_trials.py) · [Audit](../../scripts/continual/reciprocal_score.py)

Use the shared fitted motor and CL442. On the first public forecast of a new interaction compare its predicted arrival speed with the last forecast of the previous interaction. Adjust the axial coefficient in proportion to lost speed times the previous speed, normalized by squared previous speed plus .01. Use step .5 with bounded weights. Compare a fixed doubling from the same moment, and on the initial two tests, reversed credit. All actions through the common prefix matched. No desired rise, simulator contact label or time is supplied. The speed preservation objective is a design choice. A changing forecast can misidentify interactions.

| Qualified in 3 s | Adapt | Double | No gain change | Reversed |
|---|---:|---:|---:|---:|
| Stock center | 8* | 8* | 8* | 4* |
| All changes left | 5 | 10* | 4 | 3* |
| Stock right | 7* | 7* | 8* | — |
| All changes right | 5 | 5 | 4 | — |
| Irregular center | 8* | 8* | 8* | — |
| Irregular all changes left | 4 | 5 | 3 | — |

Stars indicate time limits. All clearances passed. First two adaptive fourth rises were 16.1 and 17.3 cm against unchanged 8.8 and 5.8. The fixed intervention reached 15.1 and 10.1 cm. Higher flights reduce the available count and can amplify sideways loss. On all changes left, adaptation ended early while fixed reached the cap. The four additional cases produced zero wins and one loss against fixed, including a new failure before five. **Stop the update.** This evidence does not support general learning of rebound loss.

Related reference [Padasip normalized LMS](https://github.com/matousc89/padasip/blob/master/padasip/filters/nlms.py#L108-L169) separates prediction, measurement and normalized update. Our teaching signal is a difference between successive observations in a closed physical loop. Standard linear adaptive filter convergence theory does not cover this use.

Run `python -m scripts.continual.native_batch repeat_gain_trials 0 1`, repeat with 2 3 and 4 5. Same settings and scorer as CL442. Primary, 280.00 CPU seconds.
