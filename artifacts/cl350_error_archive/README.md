# CL350 · Remembered errors improved forecasts but recent feedback won more shots

[Protocol](PROTOCOL.md) · [Archive](../../scripts/continual/error_archive.py) · [Native trials](../../scripts/continual/archive_trials.py) · [Reconstruction](../../scripts/continual/error_archive_score.py) · [Forecasts](results.json) · [Scores](scores.json)

Each visible arrival supplies a candidate correction. Compare earlier candidates against this measurement before adding it. Share prior weight between continued use, retrieval of earlier observations and formation of a new candidate. The last competes on the predictive likelihood of a new ridge estimate. The actor receives the weighted mean on the next shot. The zero hypothesis remains available. No surface ID, threshold or switch trigger enters the update.

The primary checked [River's exponentially weighted average](https://github.com/online-ml/river/blob/main/river/ensemble/ewa.py) and [ADWIN description](https://github.com/online-ml/river/blob/main/river/drift/adwin.py). We use River's order of prediction before weight update. We keep individual optical estimates with a shared probability of recall and compare retention directly with eviction after two samples. This design grows linearly in memory and update time. The current test ends after 28 observations.

| History | Nonentry optical error | Return visits after entry | Legal A / B | Ordinary legal | Stable A+B |
|---|---:|---:|---:|---:|---:|
| Archive | .894 | .931 | 14 / 13 | 20 | 22 |
| Two recent plus zero | .998 | 1.082 | 15 / 12 | 20 | 20 |
| Frozen | 1.676 | 1.619 | 13 / 9 | 20 | 13 |
| Cumulative | 1.064 | 1.083 | 15 / 11 | 21 | 19 |
| Latest | .969 | .986 | 17 / 16 | 22 | 21 |
| Last three | .999 | 1.041 | 14 / 13 | 20 | 18 |
| First only | 1.253 | 1.352 | 12 / 13 | 22 | 17 |
| CL264 binary | .947 | 1.073 | 16 / 13 | 20 | 20 |

Errors are root mean squared deviations in four CL262 standardized optical coordinates. Both changed schedules use the same 28 distinct historical earned inputs, also reused for ordinary control. Material changes on the incoming cue. All labels came from recorded camera histories, at least 1.375 ticks before contact on branches with contact. Reuse is conditional on the archived camera streams. Incoming actions are computed before the current measurement. There are no complete games here.

The archive passed the forecast screen. At block entries it scored 1.673 error versus 1.506 frozen. The advantage emerged after a new observation. It saved six and displaced one versus frozen on the changed schedules, but against latest it saved one and displaced seven. Recurrent nonentry shots yielded 11 legal versus 10 limited and 13 latest. Stop this archive. CL351 tests the exploratory latest-only control in different, active games.

Run `python -m scripts.continual.error_archive`, `python -m scripts.continual.native_batch archive_trials 0` then `python -m scripts.continual.error_archive_score`. 1,242 physical branches. Prediction and native workers used 23.91 CPU seconds. Median and p99 weight update times were 72 and 220 µs. Timing excludes perception and movement.
