# Body 13 · Learning where the ball comes back

[Protocol](PROTOCOL.md) · [Learner](../../../scripts/continual/bounce_return.py)
· [Evaluator](../../../scripts/bouncing/return_truth.py)
· [Scoring](../../../scripts/bouncing/return_score.py)
· [Practice](../../../scripts/bouncing/return_memory.py)

On 48 new simulated drops with changing physics, the predictor that
kept learning across releases reduced mean horizontal error from 11.13
to 10.28 mm vs the same learner restarting each drop. The delayed
command control scored 10.27 mm. Save the observations in practice
and keep the predictor out of the motor path. The data support learning
return position across drops. They do not establish that the latest
command caused a better bounce.

## What the learner measures

Use the [Body 12](../body12/README.md) pre-contact trigger and forecast
the horizontal offset of the next descent from the blade center. Measure
it at a vertical separation of 76 mm, including a 20 mm ball radius,
6 mm half blade thickness and 50 mm clear air for a level face. This
allows measurement even if the ball misses the paddle. Forecasts are
made before impact. An observed rising ball and a later downward stereo
crossing supply the label. Interpolate the measured blade center at both
exposures. Match labels in capture order even if the next forecast is
already out by the time the crossing is seen.

Fit a ridge regression on the difference between the next crossing and
the current projected impact. The two lateral directions share responses
to measured input vectors. Inputs include incoming position and velocity,
face tilt, motion of the blade center and normal, and acknowledged
changes in the target pose. The ball control uses only ball features
relative to the current blade. Feedback drops the command vectors.
Delayed uses the commands and tracking gaps five exchanges earlier.
The initial [fit](prior.json) uses 51 optical labels from four public
development trajectories. Cold starts without them. Frozen retains the
development fit. Reset learns during a drop and discards those changes
afterward. The location control repeats the incoming impact position.

### Reissue and association

All 88 cached [Body 11](../body11/README.md) and Body 12 trajectories
reproduced their archived qualified contact times and rise heights
exactly when their issued targets were re-applied through the simulated
drive. The [48 new trajectories](../../../scripts/bouncing/return_switch.py)
passed the same check against their original renders. Only the evaluator
uses the simulator's ball and paddle positions. It interpolates 60 Hz
relative positions after each qualified impact and before the next
contact. A low rise, a stopped run or an incomplete descent can leave
no crossing. No truth enters the predictor or the saved development fit.

The [original screen](screen/) and [repeat](repeat/) produced full-model
errors of 9.049 and 9.406 mm. The latter included one learning label
299.75 ms late on fresh 16202. A low arc had too little visible
clearance for a label, and the following arc supplied the wrong one.
The revised pairing retires a prediction after the first descent through
the clearance, a missing view, a gap or a second rise. It discarded two
labels on each cached panel. Maximum absolute label timing error on the
revised repeat was 17.44 ms. Both versions are retained. Only the switch
test uses new releases after this revision.

## Results

Mean Euclidean error in mm over matched forecasts, pooling both PAN
motor histories. Each predictor has its own independent memory per
history and sequence. A controller's movements are identical for all
predictors scored on that trajectory.

| Predictor | [Screen](revised/screen/) | [Repeat](revised/repeat/) | [Switch](switch/) |
| --- | ---: | ---: | ---: |
| Full online | 9.044 | 9.408 | 10.282 |
| Reset each drop | 9.544 | 10.313 | 11.134 |
| Frozen | 9.750 | 10.916 | 11.668 |
| Cold online | 10.208 | 10.167 | 11.009 |
| Ball | 9.134 | 9.516 | 10.404 |
| Feedback | 9.238 | 9.577 | 10.337 |
| Delayed | 9.357 | 9.522 | 10.265 |
| Location | 12.308 | 12.172 | 13.125 |

| Panel | Drops | Rises | Crossings | Forecasts | Matched | Optical labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Screen | 36 | 350 | 339 | 283 | 260 | 234 |
| Repeat | 48 | 519 | 499 | 412 | 387 | 338 |
| Switch | 48 | 463 | 437 | 362 | 336 | 300 |

On switch, 336 of 437 crossings matched forecasts. Lead ranged from
16.67 to 66.67 ms with a median of 33.33. No matched forecast arrived
late. Eleven matched offsets exceeded 76 mm in radius. Optical labels
had 8.36 mm mean error against simulation, maximum absolute timing
error 13.9 ms. The camera observations themselves have appreciable
error compared to the 0.85 mm improvement. There were no matched
forecasts for carried 17505 and 17607. Incomplete coverage can hide
important failures.

| Two drops per regime | Matched | Full | Reset | Frozen |
| --- | ---: | ---: | ---: | ---: |
| [Nominal, mixed, load, nominal](switch/a.json) | 107 | 11.825 | 12.779 | 13.393 |
| [Load, lag, nominal, load](switch/b.json) | 112 | 10.288 | 11.057 | 11.515 |
| [Mixed, nominal, lag, mixed](switch/c.json) | 117 | 8.864 | 9.702 | 10.237 |

The predictor won 30, tied six and lost ten drops against reset. The
mean per-drop gain was 1.102 mm after excluding the largest win.
It won 37 and lost nine vs frozen. On the first drops immediately
after physics switches it scored 9.263 vs 9.215 reset on 94 matched
forecasts. On the second drops within each regime it scored 10.813
vs 12.343 on 190 matches. Carry helped overall, with no demonstrated
benefit immediately after a change. Full lost to delayed on 24 of
46 scored attempts. Do not infer a command-specific benefit.

**Motor memory was a separate intervention.** Across the same 24 pairs,
persistent PAN scored 188 rises vs 275 fresh. It won five, tied four
and lost fifteen. The return predictor issued no motor commands. Its
gain cannot be counted as a control gain. A useful follow-up would
compare retention of outcome learning against retention of the motor
fit during a switch, with explicit control over which affects steering.

## Practice and reproduction

During hold the practice window processes its completed numeric log
in order. It reports prediction distances against the cameras for the
online and original fits. The new estimator persists separately from
rise and motor history. Each forecast is recorded before admitting the
later descent. A correctly forecast miss can have a small prediction
error. See [practice instructions](../../../REAL_BOUNCING.md).

Run under the [Windows simulation setup](../vision09/README.md) with
the sibling Sandbox test fixture. The first command is needed only if
the original numeric recordings are absent.

```powershell
python -m scripts.bouncing.impact_capture dev nominal load mixed repeat
python -m scripts.bouncing.return_truth dev nominal load mixed repeat
python -m scripts.bouncing.return_score --legacy
python -m scripts.bouncing.return_score --legacy --repeat
python -m scripts.bouncing.return_score
python -m scripts.bouncing.return_score --repeat
python -m scripts.bouncing.return_switch a b c
python -m scripts.bouncing.return_score --switch
python -m scripts.bouncing.return_score --export-prior artifacts/real_bouncing/body13/prior.json
python -m pytest -q tests/test_bounce_return.py tests/test_bounce_impact.py tests/test_bounce_ready.py
```

The runs directory holds the numeric camera, action and evaluator
records locally. The JSON files here contain the per-drop scores and
the development prior. Physical bounce performance remains unverified.
