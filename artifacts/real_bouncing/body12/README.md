# Body 12 · Learning to estimate rise height from earlier drops

[Protocol](PROTOCOL.md) · [Early records](early/) · [Late records](late/)
· [Development fit](prior.json) · [After-hold learner](../../../scripts/bouncing/impact_memory.py)

On 48 new simulated attempts, the original [Body 11](../body11/README.md)
test and a later timing window used the same trajectories. The public
features, regression and independent event matching are unchanged. The
late rule issued 412 forecasts, matching 402 of 519 qualified rises
(77.5%). Median lead was 35.42 ms, range 14.58–64.58 ms. The early
rule issued 421 forecasts, matching 408 with median lead 62.5 ms.
Neither had a late exclusion. The two rules can cover different events.
From 494 optical candidates, the late rule found 382 learning labels
and early found 388. Approaches without enough stereo history, including
some first descents and turns, can be absent. Unmatched estimates are
not evidence of an actual bounce.

| Input and training | Early MAE, mm | Late MAE, mm | First two late | Later four late |
| --- | ---: | ---: | ---: | ---: |
| Online full | 20.00 | 18.53 | 20.57 | 16.93 |
| Frozen full | 22.35 | 20.07 | 20.77 | 19.52 |
| Cold full | 24.33 | 23.56 | 30.68 | 17.97 |
| Feedback | 20.07 | 18.45 | 20.23 | 17.04 |
| Delayed commands | 20.02 | 18.70 | 20.20 | 17.53 |
| Ball | 19.64 | 19.35 | 20.14 | 18.73 |
| Incoming height | 20.28 | 19.85 | 20.59 | 19.27 |
| Constant 160 mm | 41.13 | 41.36 | 39.63 | 42.73 |

Online full won 30 attempts, tied eight first drops and lost ten vs
frozen. Removing the best gain leaves 2.39 mm average improvement per
remaining attempt. On 16 of 114 rises where frozen was within 10 mm,
full exceeded that tolerance. Full beat delayed on 31 attempts and
feedback on 30. Weighting by individual rise, feedback still had lower
error than full. **The command test failed.** Leave motor control unchanged.

## Observational learner for practice

The simpler feedback regression needs public optics and measured paddle
motion. Accepted command records determine when an estimate can be made.
It does not use target changes as regressors. The frozen feedback
comparison was added after examining the full regression results. The
following numbers are exploratory. They do not prove a motor effect.

| Environment | Matched | Adaptive feedback MAE, mm | Frozen feedback MAE, mm |
| --- | ---: | ---: | ---: |
| Nominal | 111 | 18.39 | 20.35 |
| Load | 66 | 17.11 | 22.68 |
| Mixed | 142 | 19.81 | 19.83 |
| Lag | 83 | 17.28 | 20.16 |
| All | 402 | 18.45 | 20.51 |

The adaptive feedback fit improved on 30 attempts, tied eight, and lost
ten. The mean whole-drop advantage was 3.30 mm after removing the best
gain. Improvement under mixed physics was negligible. The public
development fit uses 53 contacts from 473–476 and contains no physical
data. The deployed after-hold estimator reproduced all 402 forecast
errors for both feedback models. Motor sequences scored 267 fresh
and 252 with carry. The first attempts match within each environment.

The window evaluates pre-contact prefixes after the motor loop has
requested hold. Its reported errors compare to optical estimates only.
The independent physical height is unknown. The current fit, number of
matches and latest predictions are saved in a separate local file. The
next drop sees that history. A fresh-start comparison writes separately.
Failure of this diagnostic leaves the motor checkpoint intact. The
predictor has no role in arming, stopping or selecting joint movements.

## Reproduce

Use the Windows setup from Body 11. The first command also regenerates
the four development attempts. The last command writes a local copy
of the public seed statistics for comparison with `prior.json`.

```powershell
python -m scripts.bouncing.impact_capture dev repeat
python -m scripts.bouncing.impact_score --repeat
python -m scripts.bouncing.impact_score --export-prior runs/body11/rebuilt.json
```
