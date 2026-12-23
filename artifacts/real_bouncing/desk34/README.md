# Desk 34 · Keep lift while correcting tilt

Ready now redistributes an existing pitch correction after an observed
rise. It keeps the direct CL694 joint proposals, response-based timing,
camera pipeline and return controller. The change added 5 successful
repeats on 240 rendered attempts and 19 on 456 numeric attempts.
**No hardware was opened. Repeated real bounces remain unverified.**

## Why change the split?

The parallel shoulder, elbow and wrist axes have similar effects on
face pitch but different effects on height. Damping each equally can
cancel lift on the joint doing most of the work. In one of four old
physical traces, 267 ms after activation, the elbow target was 7.03°
above home in the lift direction and the encoder showed no travel.
The wrist had moved 1.67°. Starting from no previous response estimate,
the model's proposed shoulder/elbow/wrist shares changed from about
44/22/34 percent to 41/41/18. The old data only show how the model
would apportion a correction if enabled. They cannot tell us whether
a ball hit occurred, what caused the lag or how the arm would have
responded to different targets. All 251 exchanges replayed under the
original four log profiles.

[Allocation](../../../scripts/continual/bounce_leverage.py) uses the
[Desk 22](../desk22/README.md) response bank. For each joint, average
the predicted upward speed over the first four 30 Hz intervals of a
virtual lift, then average over models using the current joint's
probabilities. These depend on previous acknowledged targets, encoder
errors and the decaying prior. The virtual movement stays inside the
estimator. A softmax of negative upward speed divided by 25 mm/s
assigns more of the correction to less productive axes. Its scale
is an engineering choice. The combined pitch change is preserved in
radians before the normal step, backswing, workspace and joint limits.
Clipping and servo lag can still change the realized tilt.

This requires a known lift pose, a nonzero response weight from an
earlier drop and a rise in camera observations. A rise is a proxy for
a return flight. It can occur without a real contact. The first drop
after Ready has zero weight. The same session can carry changed
learning into later drops, including their initial commands. No new
sensor, reward label, calibration step, motor setting or backpropagation
is involved. New logs use `pitch_allocation` set to `leverage1`.
Earlier logs keep the equal split.

## Offline evidence

A repeat requires at least two active impacts with upward surface
speed above 10 mm/s and ensuing rise of at least 45 mm, plus a settled
return. All attempted drops count. A triple counts three such hits
regardless of return. Physical contact truth is only available to
the simulation scorer.

The exploratory 96 numeric drops gave 46 repeats for equal allocation,
51 for the new split throughout, 42 for favoring high-speed joints,
41 for the new split only before a rise and 51 only after a rise.
A constant model mixture throughout reached 51 and rotating the
joint probabilities reached 50. We selected the after-rise variant
because it displaced one success against six gains, compared with
three displaced against eight gains throughout. The pilot is excluded
from all totals below.

| New drops | N | Equal | Learned split | Frozen inverse | Fixed mixture | Rotated probabilities |
|---|---:|---:|---:|---:|---:|---:|
| Numeric, recorded clocks | 168 | 86 | 92 | 89 | 91 | 90 |
| Numeric, synthetic jitter | 288 | 112 | 125 | 125 | 124 | 119 |
| Rendered, recorded clocks | 72 | 26 | 27 | 27 | 27 | 27 |
| Rendered, synthetic jitter | 96 | 30 | 32 | 31 | 31 | 31 |
| Rendered, camera turns | 72 | 19 | 21 | 21 | — | — |

Equal is the previous online Ready controller. Frozen keeps the new
split and response estimates with the table inverse fixed. Fixed
averages all virtual drive models uniformly, retaining geometry and
local travel limits. Rotated moves the fitted model probabilities
to the wrong pitch joint while preserving each joint's geometry.
The latter two controls change only allocation. Both still use the
same adaptive follow-up timing. Rendered panels use the same rim,
hand-motion check and processing charges in all conditions. The turn
moves the table view by 35–65 horizontal pixels with perspective and
roll starting 235 ms after release. It does not move the wrist camera.

| Metric | Numeric equal | Numeric new | Rendered equal | Rendered new |
|---|---:|---:|---:|---:|
| Acquired | 456 | 456 | 237 | 237 |
| Triggered | 441 | 441 | 201 | 201 |
| First impact upward above 10 mm/s | 316 | 316 | 138 | 137 |
| Median second impact speed, mm/s | 59.5 | 79.5 | 17.5 | 33 |
| Second impacts observed | 426 | 426 | 218 | 217 |
| Assisted hits | 604 | 629 | 252 | 257 |
| Repeats with settled return | 198 | 217 | 75 | 80 |
| Repeats in first two drops per drive | 40 | 45 | 42 | 45 |
| Repeats on changed profiles | 106 | 117 | 34 | 37 |
| Triples | 20 | 23 | 9 | 9 |
| Settled returns | 431 | 431 | 198 | 198 |
| Edge endings | 353 | 351 | 185 | 187 |

Numeric trials start with generated observations, so acquisition is
automatic. Rendered trials place synthetic objects over saved local
backgrounds, with two camera rates, timing variation, blur, lighting,
hand withdrawal and joint/load changes. These are paired seeds with
history carried across profiles within each panel. They are correlated
and use a simplified contact model. Median speeds condition on reaching
a second impact.

* Numeric gains and displaced successes were 21 and 2. One gain had
  a first changed command before first impact. The rest diverged later.
  Removing the best panel/drive group leaves a net gain of 15.
* Rendered gains and losses were 5 and 0, all diverging after first
  impact. Removing the best group leaves a gain of 4. The split was
  used in 94 of 240 drops. Many drops never supply a visible rise or
  sufficient previous response.
* Against the matched frozen inverse the new controller gained 18
  and lost 15 numeric repeats, gained 2 and lost 1 rendered repeat.
  Rotating the inverse action labels scored 127 versus 125 on the
  288-drop numeric confirmation. Evidence for correct inverse credit
  as the cause of this improvement is weak.
* On the first numeric check and the two stationary rendered checks
  respectively, fresh motor and response fits scored 91/168 and
  59/168, cold and passive hold both scored zero on each, and reset
  scored 5 and 2. Fresh retains the pitch response scalar.
* Fixed allocation was close and had **more** numeric triples, 28
  versus 23. We chose the learned split for repeat counts and second
  impact speed. The lead over fixed was only two numeric repeats and
  one stationary rendered repeat. The experiment supports the change
  from equal allocation more clearly than a benefit from learning
  the shares. Sustaining the ball near center remains unresolved.

## Reproduction

Run from the project root using the local Python environment. Each
row below uses `python -m scripts.bouncing.leverage_score STUDY --first SEED --count COUNT --out FILE`.
Use a distinct JSON file per invocation. For numeric rows use the
first seed for ordinary profiles and add 100 with `--transfer` for
changed profiles. For rendered rows repeat that pair at `--fps 20`
and again at `--fps 30` with 200 added to both seeds.

| Study | Seed | Count | Clock and order | Background |
|---|---:|---:|---|---|
| pilot | 163000 | 4 | recorded | numeric |
| check | 163200 | 7 | recorded, `--reverse` | numeric |
| confirm | 165000 | 12 | `--synthetic` | numeric |
| check | 164000 | 3 | recorded, `--reverse` | 9 |
| check | 164400 | 4 | `--synthetic` | 10 |
| turn | 165400 | 3 | recorded, `--reverse` | 7 |

For each background use `--background` with the zero-based entry
from `runs/visibility/held/*.npy` sorted by name. Photographs and
recorded clocks are private local inputs. Omit the background and
use `--synthetic` for a portable variant with different results.
Run `python -m scripts.bouncing.leverage_audit FILE ...` for metrics
across common roles, or pass `runs/ready/drops` alone for the old
encoder histories. For arbitrary paired comparisons use
`python -m scripts.bouncing.label_audit --paired relative frozen FILE ...`.
