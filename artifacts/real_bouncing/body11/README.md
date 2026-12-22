# Body 11 · Predicting the next rise before impact

[Protocol](PROTOCOL.md) · [Observer](../../../scripts/continual/bounce_impact.py)
· [Nominal](nominal.json) · [Load](load.json) · [Mixed](mixed.json)

The question is whether the last accepted joint target tells us what
the ball will do. This is an observational test. All predictors see the
same CL694-seeded PAN movements, under both fresh and full carry policies.
No forecast changes a motor output.

Use the last three or four contiguous stereo captures and their actual
timestamps to fit an arc with 9.81 m/s² downward acceleration. Forecast
the descent to 26 mm above the measured blade center. At the first
acknowledged exchange with 12–75 ms to the estimated crossing, predict
the next rise. Require the predicted lateral offset to be within 100 mm
and seven consecutive exchanges to compare commands of different ages.
Skip gaps, late writes, mono captures and repeated estimates of the same
approach. This local model can miss contact on a moving or tilted blade.

All regressions predict a residual from 160 mm with ridge strength four.
Ball uses estimated incoming energy expressed as height. Feedback adds
two vertical paddle velocity estimates, time to crossing and lateral
distance. Full adds the last two changes to the acknowledged target
height and target height minus measured height. Delayed uses those
same command channels from five exchanges earlier. The full cold model
starts with zero coefficients. The others start with 55 camera-labeled
observations from four simulated development drops.

Freeze all estimates before fitting any label from the same attempt.
Use only [optically inferred](../vision09/README.md) rises for learning.
Pair once within 45 ms of the expected crossing, strictly after the
command acknowledgement. The independent evaluator compares forecasts
to qualified rises with its own contact times. Its data never train the
predictor. Missed contacts have no height label. Scores are conditional
on a successful match, so a forecaster cannot use them as success rates.

## Results

Of 350 qualified rises, 267 matched forecasts across 36 simulated
attempts. There were 284 forecasts, 332 optical candidates and 257
matched optical labels for learning. The lead to actual contact ranged
from 18.75 to 100 ms with median 62.5 ms. No matches were removed for
being late. Each motor sequence starts at the same development fit
and sees only its own prior attempts in that environment.

| Predictor | Mean absolute error, mm | First two drops | Remaining four |
| --- | ---: | ---: | ---: |
| Online full | 21.56 | 20.77 | 21.89 |
| Frozen full | 23.24 | 21.36 | 24.02 |
| Cold full | 25.73 | 32.27 | 23.03 |
| Feedback | 21.46 | 20.65 | 21.79 |
| Delayed command | 21.51 | 20.05 | 22.12 |
| Ball | 20.89 | 19.53 | 21.45 |
| Incoming height | 20.94 | 18.54 | 21.93 |
| Constant 160 mm | 38.66 | 40.77 | 37.78 |

Online full improved on frozen on 24 attempts, tied the first six
and lost six. Removing its best whole-drop gain leaves 2.27 mm mean
improvement across the other attempts. Of 70 rises frozen predicted
within 10 mm, 10 moved outside that band. Full lost to feedback on
20 attempts and to delayed on 21. Full versus frozen errors were
22.98 vs 23.69 nominal, 21.48 vs 24.72 loaded, 20.40 vs 21.93 mixed.
Fresh motor sequences scored 207 total rises and full carry 143.
Both supplied the same first attempt per panel. These comparisons are
correlated and cover different trajectories after that point.

**Decision.** Reject command-conditioned control on this result. A
later 12–46 ms window improved on these same releases and motivated
[Body 12](../body12/README.md). Test it independently.

Run in the [Windows practice environment](../vision09/README.md) beside
the Sandbox checkout. The capture driver separates public numeric
records and simulation-only scores under the ignored `runs/body11`.
The score command reads the evaluator only after predicting and fitting
each drop. JSON errors are signed forecast minus evaluator height in mm.

```powershell
python -m scripts.bouncing.impact_capture dev nominal load mixed
python -m scripts.bouncing.impact_score
```
