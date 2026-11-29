# TT172: early warning gave motion authority, additive body contrast failed

The fixed learned correction changed real early joint motion on all five held
warnings, but rescued **0/4 same-incoming misses**. It preserved the one actual
paid false warning. More fundamentally, actual body distance to the fitted
paid endpoint became **worse on all five**, both at handoff and at the training
median clock. This rejects the additive control premise: the ordinary current
movement is not the fitted average failed continuation. An outcome-conditioned
velocity difference is not a closed-loop target servo.

## What was learned and frozen

The exact TT160 `0.65-body` classifier, normalization and **0.5** threshold were
loaded unchanged. A warning uses the first even control tick with a standard
current inward RGB track in .37<y<=.65 m, current own q[:5], and issued-reference
lag. The cue resets only after the public scalar own legal-return reward.
The standard tracker can propagate through a brief occlusion; a scheduled
camera tick is not necessarily a fresh valid detection. No dense/altered
optics, native ball measurement, shot label, seed or release ID enters control.

The 48 TT160 training games supply **318** actual public .65→-.25 gate pairs:
274 paid returns and 44 misses. Targets are observed average joint velocities
`(q_later-q_early)/elapsed`. Separate fixed linear ridge-8 fields predict paid
and failed velocities from the 16 early visual/body/lag values. Normalization
is the frozen training normalization; no held outcome fits a parameter.
Successful later pan and wrist positions have .405/.392 rad standard deviation,
so this is a varying learned body movement rather than a fixed home posture.

The action was a signed offset to ordinary desired references:

```
offset = clip(.35 * .20 * (predicted_paid_velocity - predicted_failed_velocity),
              -.12, .12)  # radians, five joints
```

The .20 s factor is the observed training median gate duration. Offset rises
over four controls, fades in the final four of a 12-control window, and stops
at the first observed y<=-.25 m or after 12 controls. An early phase handoff
can precede the end of the fixed fade. The ordinary actor and body observer
continue every control with actual q and the actual issued reference; ordinary
late search starts beyond y<-.49. Only one correction is allowed per game.
There are no replayed stroke sequences or newly hardcoded poses. The body
field stays frozen during assessment; ordinary late motor credit still learns
from actual own rewards.

## Physical preflight and complete fixed diagnostic

`protocol.json` was sealed before native actions. Each source pregame memory
was recovered from actual 12-game checkpoints. Every archived before/after
768-row digest matches through reconstruction. Both arms resume the identical
actual serial boundary, use ordinary live credit, and stop after the specified
target opportunity pays or naturally misses.

The first two predeclared first-offer warnings had to produce >.005 rad actual
encoder separation and >.02 normalized command separation before extending to
the remaining three cases. Both passed. All five target release IDs are
disjoint from the 48 training games. These were already inspected classifier
warnings, including one known false warning, so they are a **mechanism
diagnostic**, not new warning generalization or broad qualification.

| Release / leg | Warning | First changed control | Controls to handoff | Max actual prehandoff q change (rad) | Target legal return, stock / correction |
|---|---:|---:|---:|---:|---:|
| 9230 / 0 | .78274 | 48 | 10 | .08100 | 0 / 0 |
| 15456 / 0 | .51654 | 50 | 12 | .01860 | 0 / 0 |
| 11667 / 0 | .59495 | 54 | 12 | .03665 | 0 / 0 |
| 11242 / 8, false warning | .63719 | 794 | 11 | .05466 | 1 / 1 |
| 6903 / 7, slow initial optical track | .65861 | 698 | 10 | .01492 | 0 / 0 |

Every stock arm exactly reproduced its archived action/native-event prefix.
Every actual first warning matched the frozen source tick, visual PV, q and
reference lag exactly. All pre-warning commands matched within each pair.
All five incoming far contacts, near-table bounces and upstream receive-line
records matched exactly between arms. Thus the absence of rescue is not an
unmatched incoming ball or a nonexistent motor intervention. The full command,
public observation, learning, motor-audit and native referee receipts remain
in `paired.json.gz`.

## Why this action model is rejected

For diagnosis, the fixed fitted paid endpoint is
`q_warning + .20 * predicted_paid_velocity`. At +.20 s on the three development
warnings, Euclidean encoder distance to this endpoint changed:

| Release | Stock (rad) | Correction (rad) |
|---|---:|---:|
| 9230 | .09298 | .16097 |
| 15456 | .22055 | .23600 |
| 11667 | .19668 | .23281 |

The same direction failure holds at each actual earlier handoff and on both
remaining diagnostics; `summary.json` retains both clocks. These are observed
own encoders, not a nominal predicted movement. The fitted paid-minus-failed
average does not account for the current ordinary command, reference lag,
saturation and feedback response. Adding it to that command moved the body
away from its own proposed paid target. Strong warning lead and real actuator
authority survived; useful early action did not.

No warning threshold, field fit, gain, bound, duration or radius sweep followed.
A separately registered direct feedback servo must first prove better physical
target attainment before any new game course; this failed additive field is
not a deployable improvement.

## Cost and reproduction

One **nice 3** native worker executed **3,810 actual 60 Hz controls**, including
all exact prefix replays in both arms. Total recorded execution cost, including
actor/camera setup within the assessment, was **101.981 CPU s / 357.709 wall s**.
Imports, fitting and the zero-native gate audit are separate. Standard stereo
acquisition remains 30 simulated Hz with fixed original cameras; there is no
wall-rate claim. There was no unrecorded retry or additional native course.

`zero-native.json` records unchanged disabled output/input bytes, exact frozen
classification on all 193 held cues (eight alerts, seven actual misses), and
the bounded 12-control handback. It takes zero actual plant steps.

```
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
python -m scripts.experimental.tt172_body_report
```

This rechecks source hashes, exact inputs/prefixes/incoming balls, payments,
prehandoff authority, paid-target distances and costs without physical steps.
The training and native modules refuse to replace their frozen results. All
failed and successful selected outcomes are included; none was promoted as a
new return skill.
