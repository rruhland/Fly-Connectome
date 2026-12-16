# CL355 · Table experience helped predict stopping distance, but a reference cue beat it

[Protocol](PROTOCOL.md) · [Estimator and replay](../../scripts/continual/reversals.py) · [Records](results.json.gz) · [Causality and censoring tests](../../tests/test_reversals.py)

Sol 6.2 high motor_papers identified two useful mechanisms. [Ruckig](https://github.com/pantor/ruckig/blob/4b30fdc917360740092b6a07baa263876d9ba15d/include/ruckig/input_parameter.hpp#L307-L331) screens future limit violations given the current velocity, acceleration and jerk limit. [LWPR](https://github.com/ipab-slmc/lwpr/blob/4252d6966d0e11782cee28c0bd3ea643cf281806/src/lwpr_aux.c#L646-L688) discounts local regression statistics. The primary checked both sources and tested a prerequisite for a learned joint-limit intervention. Can the public motor record teach how far a joint travels after the commanded increment turns or stops? This simple predictor uses discounted least squares with fixed joint and sign keys and a common prior. No gradient training, trajectory planner or command changes.

Fit online through all 24 CL349 center games. At each CL317 wrist-only release independently restore this memory. Score distance from reversal to the furthest observed position before motion first stops. Write a clean label only once that outcome is observed. A command reversal near a stop can yield an artificially short stopping distance, so censor these observations. Include the remaining examples in temporal order and count the first five clean predictions per release ordered by issuance tick and joint index.

| Source | Reversals | Clean | Near bound | Clean near bound |
|---|---:|---:|---:|---:|
| Table | 650 | 379 | 17 across 9 games | 0 |
| Wrist | 157 | 116 | 0 in 4 releases | 0 |

On table, 122 observations were censored at joint limits, 146 timed out and three were truncated. During bouncing 41 resumed forward drive before stopping.

| Mean absolute distance error, mrad | First five per wrist release | All wrist |
|---|---:|---:|
| Table prior and live updates | 2.12 | 1.77 |
| Frozen table prior | 2.16 | 1.98 |
| Start empty, update live | 5.74 | 2.25 |
| Global learned velocity multiplier | 16.77 | 10.80 |
| Current increment | 6.69 | 3.83 |
| Positive reference lead | **1.66** | **1.00** |

**Stop.** Early prediction benefited from table experience against an empty model. But the remaining distance to the public reference already predicted the result better, even leaving out any single release. There were no clean near-limit labels on either task under this definition. No behavioral improvement or hardware result. Replay used .41 worker CPU seconds. Run `python -m scripts.continual.reversals` under CL161 settings in a scratch checkout.
