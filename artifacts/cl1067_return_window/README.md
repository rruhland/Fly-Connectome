# CL1067 · The next approach was predictable within limits

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/return_window.py) · [Results](results.json)

The [CL916](../cl916_smooth_recovery/README.md) smooth recovery cost returns. Before changing recovery duration again, use the first public departure at recovery onset to predict how many 60 Hz steps are available until the next approach. Learn a regularized linear estimate from reciprocal forward velocity, vertical velocity and visibility. Add the lower tenth percentile of the training residuals. The constant uses the unconditional tenth percentile of 159 [CL909](../cl909_intercept_games/README.md) intervals. Start cold at zero. Give continual models the duration only after observing the next cue. Exclude the end of each point. All 179 departures in the three test histories were visible.

| History | Intervals | Window min / median | Constant | Frozen | Continuing | Cold | >1° from home at cue |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1065 sample only | 59 | 37 / 71 | 2.43 (3) | 2.10 (7) | 2.11 (7) | 2.49 (12) | 15 |
| CL1066 current | 60 | 39 / 69.5 | 2.40 (4) | 1.92 (8) | 1.88 (6) | 2.32 (8) | 13 |
| CL1066 recent | 60 | 40 / 63.5 | 2.29 (7) | 1.73 (8) | 1.72 (7) | 2.13 (7) | 13 |

Entries show tenth-quantile loss in cycles and number of overestimates in parentheses. Continuing reduced worst overestimates to four cycles or less against six to nine for the constant. It passed the screen only on recent. A better typical forecast alone cannot justify slowing recovery.

The arm was over one degree from its starting reference on at least one joint at 41 next cues. Time until sustained proximity is measured retrospectively. The reported value for a miss is the window plus one, a censoring marker. [CL1068](../cl1068_reference_drift/README.md) checks whether the arm was actually moving. The two CL1066 histories share launches. No command was changed.

Run `python -m scripts.continual.return_window`. Recorded Python CPU .88 seconds.
