# CL956 · Learning to correct drift recovered two long runs

[Protocol](PROTOCOL.md) · [Online learner](../../scripts/continual/shaft_learning.py) · [Replay and policy audit](../../scripts/continual/shaft_learning_score.py) · [Results](results.json)

**On eight development drops, learning from measured motion matched the supplied centering rule at 72 active strikes, up from 45.** The two long rescues happened on 86406 and 86410. Median longest active run stayed at 2.5. Three runs were still going at the eight-second cutoff.

| Steering | Active | Near 16 cm | 86402 | 86406 | 86410 | Reversals/s | Jerk/speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL952 unchanged | 45 | 14 | 24 | 5 | 9 | 15.00 | 677 |
| Supplied position feedback | 72 | 43 | 23 | 21 | 21 | 16.47 | 669 |
| Learn with unit response | 63 | 36 | 23 | 12 | 21 | 15.88 | 731 |
| Learn from requested tilt | 71 | 38 | 23 | 20 | 21 | 15.88 | 731 |
| Learn from delivered tilt | 72 | 43 | 23 | 21 | 21 | 15.88 | 731 |

The other five drops totaled seven active strikes per policy. All had seven active second contacts, five active pairs, four runs through fourth, one missed release and no movement during four holds. The learned advantage over requested tilt was just one active strike. Treat attribution to angle measurement as weak. Reversals and jerk per speed rose within the 10% screen relative to unchanged. Median excursion at four common stops was .005° for both delivered and unchanged. This is no proof of safe motion.

## What updates during the drop

Start with no extra steering. Fit one coefficient mapping optical displacement along the shaft to an adjustment of lateral velocity in the existing pitch readout. When a new flight is optically confirmed, take its first three shaft velocity estimates. Predict signed displacement after one flight from the previous offset and the forecast duration. Use this estimated error to teach the earlier decision. The side-view position relative to the prepared paddle, the goal of zero displacement, a model of how tilt changes velocity and a nominal flight-time relation are supplied. The coefficient and an estimate of the motion's effectiveness are learned. No programmed stroke or contact label.

Estimate the ball's response with an online regression from twice provisional vertical speed times delivered tilt in radians to the observed change in lateral speed. Seed it at unity with 50 mm/s uncertainty and limit the fitted factor to .5–2. For each new lesson, add the predicted position error divided by flight duration and that response factor to the earlier velocity correction. Regress the corrected value on the preceding position, starting with a zero correction at 38 mm. Recompute on every eligible transition. Here this fit restarts on every drop. A later loss with no observed departure gives no extra label. This limitation matters for the short runs.

All policies retain the CL952 body learner, assisted calibration, two cameras, simulated release checks and passive first strike. Verified issued commands, response weights, observations, contacts and stops. Independently recomputed 67 delivered-angle lessons and checked first command differences follow an update. [CL957](../cl957_shaft_transfer/README.md) tests new releases and memory. Recorded Python CPU 314.77 s excluding Node.

```sh
python -m scripts.continual.native_batch shaft_learning 0 1 2 3
python -m scripts.continual.shaft_learning_score
```
