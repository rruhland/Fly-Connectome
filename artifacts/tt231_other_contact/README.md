# Watching the other paddle did not improve the arm's collision model

The far paddle supplied measurable real interaction experience, but its fitted
whole contact law transferred poorly to the receiving arm. Far-only training
increased held own-arm outgoing-velocity error from .408 to .698 m/s. Pooling
the experiences increased it to .490 m/s. The sealed transfer gate failed, so no
new motor choice, controller integration or whole-game course was run.

The useful distinction is between normal and tangential response. The fitted
normal impulse multiplier was almost identical across bodies: 1.84189 from own
experience and 1.83978 from far experience. The tangent multiplier differed:
.23353 versus .53860. The ordinary arm already supplied the useful normal
coefficient. Adding the far body's larger tangent response made its own held
predictions worse. This does not prove that observational learning is impossible,
or identify whether unobserved spin, axial paddle rotation, visual motion error
or different mounting caused the discrepancy.

## What was physically acquired

The first six original CARRY practice tapes were fixed before acquisition, each
limited to its first 900 controls. The original centered arm, plain ball, fixed
exterior cameras and continuously randomized physical partner were unchanged.
The already issued **own** commands were physically replayed. There were no new
opponent draws, selected outcomes or far motor commands in the learner.

All six replays matched every issued action and native event prefix exactly.
This allowed their RGB images to be joined with the previously acquired TT75
120 Hz public stereo ball centers at matching timestamps. The new camera images
were acquired at ordinary 30 Hz in a fixed, wider 304×140 crop per eye. Four
source points completed naturally; the two longer points were cut at the fixed
900-control acquisition bound. These are observation replays, not newly won games.

| Source release | Actual controls | Stereo pairs | Completed source point |
| --- | ---: | ---: | --- |
| 4179 | 441 | 221 | yes |
| 3361 | 900 | 450 | no, fixed acquisition cut |
| 9519 | 113 | 57 | yes |
| 9080 | 203 | 102 | yes |
| 11365 | 278 | 139 | yes |
| 5349 | 900 | 450 | no, fixed acquisition cut |

The acquisition used **2,835 real control steps, 1,419 actual stereo pairs,
39.275 CPU seconds and 65.986 wall seconds**, including compression and saves.
The predeclared maximum was 120 CPU / 1,800 wall seconds. There was one nice8
worker. Its imports/compilation preceded the measured clock. Analysis used
7.221 CPU / 9.004 wall seconds; post-fit audit is separately metered in its receipt.
No worker remains active.

The actual far-contact image panel is [actual-far-contact.png](actual-far-contact.png).
The visible face is only about 8–12 pixels wide. The wider crop avoids the old
TT57 crop's documented face exits; it does not manufacture orientation detail.
The panel shows six actual neighboring frames around the first publicly detected
far kink of release 4179, in both eyes. It contains no segmentation or simulator
geometry rendering.

## Public measurements and the transfer test

The TT50/TT57 archive supplied a warning, rather than a collision teacher: its
raw crops stopped at the far hit, and its later ball label was already after a
table rebound. Treating that label as immediate paddle departure would invent an
unobserved transition. TT82/TT89 used private partner simulations and were
excluded from training here. TT215 supplied the bounded censored-leg approach
for recovering effects across short optical occlusions.

The detector fits independent gravity-adjusted ball legs on either side of a
visible y-velocity reversal, with at least six RGB points per side, a maximum
135 ms blind gap, at most 6 mm leg residual, and at most 16 mm disagreement at
their inferred meeting. No referee timestamp or contact label locates a window.
It identified 28 far and 25 own contacts in the six practice prefixes. Every far
contact had three prior/current frames supporting the frozen TT57 circular-disk
stereo fit. These infer center, normal and motion. A fixed background is estimated
from training RGB only. Known own kinematics and earlier/current encoders provide
the corresponding own paddle geometry. No partner pose or velocity is read.

For incoming velocity v, inferred local paddle velocity u and unit face normal n,
the model is

```
d = u - v
N = (d · n) n
T = d - N
predicted_outgoing = v + a N + b T
```

The two coefficients are fitted by bounded linear least squares, a∈[0,3] and
b∈[0,1], with one total weight per physical interaction. There is no backprop,
named stroke, seed, release ID, far action or requested target in the features.
Both successful and failed optical deflections are retained without reward
filtering. Spin and axial paddle twist are unobserved. This is a small geometric
material-response hypothesis, not an inferred far-arm controller.

The 25 own and 28 far practice interactions train the own-only, far-only and
pooled models once. The held set comprises **143 own-arm optical contacts from
24 disjoint release IDs** in the completed ordinary TT75 stock32 receipts; other
draws have no supported own optical kink. These are historical held trajectories,
not new independent games. Actual attained pre-impact encoder states evaluate
the collision law; they are not proposed as an early policy input. A future
controller would have to supply candidate-predicted geometry from its ordinary
body model instead.

| Training evidence | a | b | Held mean vector error | Held median | Held 90th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unfitted specular reference | 2.00000 | .00000 | .635 m/s | .593 | 1.077 |
| Own only, 25 interactions | 1.84189 | .23353 | **.408 m/s** | .348 | .698 |
| Other only, 28 interactions | 1.83978 | .53860 | .698 m/s | .653 | 1.018 |
| Pooled, 53 interactions | 1.84079 | .33377 | .490 m/s | .445 | .757 |

Equal-release mean errors are .620/.410/.711/.494 m/s in the same order. The
predeclared gate required at least 12 far interactions across three releases,
and a far-only or pooled mean-error reduction of at least 15% against **both**
own-only and the specular reference, without a worse 90th percentile. Sample
support passed; transfer failed. The specular reference is deliberately simple
and is **not** the stock controller's complete physical forecast, so the own-only
improvement over it is not evidence of a better deployed motor policy.

A separate post-fit decomposition gives own-only versus far-only normal mean
absolute errors .282/.286 m/s, but tangent-vector errors .247/.604 m/s. It adds
no new fitted variant. Post-fit native referee grading matches all 28 far, 25
practice-own and 143 held-own optical detections to actual blade contacts.
Median absolute timing errors are .244/.429/.414 ms and patch-location errors
11.14/8.08/8.57 mm respectively. Those private fields are confined to grading
after the sealed public fit; they never select measurements, align fitting
windows or train coefficients.

## Why this did not become a motor teacher

[Behavioral Cloning from Observation](https://www.ijcai.org/Proceedings/2018/687)
(Torabi, Warnell and Stone, IJCAI 2018) learns an agent-specific inverse dynamics
model from the agent's own experience before inferring actions from a
demonstrator's state transitions. That requirement matters here: observing a
far carriage's useful effect does not establish which reachable five-joint arm
motion will produce it. This experiment tested the more modest reusable contact
law first. The other body supplies the right normal coefficient, but adds no
measured benefit beyond the available own evidence and harms the coupled law.
No unfamiliar incoming ball received a new voluntary action, and no new return
or online learning gain is claimed. No radius, coefficient, geometry threshold,
camera rate or model sweep followed the negative result.

## Receipts and reproduction

The original acquisition and analysis protocols remain sealed at SHA256
`873c04083f566e78cc2c6608f539144bc92a6072b767b6f721760d7a44d7d9d5`
and `945c9d16c4a7e0527fdd2cf80a36b24b35d0b632c1a13bd3affd7fb84a993728`.
All source/data hashes, complete per-release errors, supported measurements and
native post-fit grading are retained in [protocol.json](protocol.json),
[analysis.protocol.json](analysis.protocol.json), [acquisition.json](acquisition.json),
[transfer.json](transfer.json) and [postfit-audit.json](postfit-audit.json).
The six `public-*.npz` files contain only actual cropped RGB, timestamps, own
encoders and paired public RGB ball centers. The scorer never trains from the
separate native audit event receipt.

```sh
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nice -n 8 /workspace/Fly-Connectome/.venv/bin/python \
  -m scripts.experimental.tt231_contact_transfer analyze
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python \
  -m scripts.experimental.tt231_contact_audit
```

These commands replay the analysis only: no game, action, physics step or render.
The fitted analysis initializes the known own kinematic installation only for
encoder-to-paddle evaluation. The acquisition command intentionally refuses to
overwrite its paid receipt. Focused zero-native checks verified reversal versus
continuous-flight detection and exact recovery of a known two-coefficient law.
