# TT177: real target tracking improved; real receiving did not

The direct encoder-feedback controller fixed TT172's first-stage direction
failure. It reduced physical joint-target error **and** fitted-velocity error
on all three development warnings. Target error also fell on all four newly
drawn acted warnings. Nevertheless, **none of the seven warned misses became
a paid return**. In the eight-pair fresh course, own returns were **27 / 27**,
with zero same-incoming rescues or losses. The predeclared first-eight stop
fired; the reserved second eight games were not run. No controller promotion
or gain/threshold/target sweep follows.

## Fixed learned target, different feedback rule

The warning is still the exact frozen TT160 `0.65-body` readout and threshold
0.5. Its inputs are the standard 30 Hz exterior stereo PV, current own joint
positions and issued-reference lag. Only the existing scalar own legal-return
history resets the cue. A scheduled camera tick can use a briefly propagated
track; a cue is not a privileged physical phase observation.

The paid velocity field is unchanged from TT172's actual training receipts:
318 .65→-.25 public body transitions from 48 training games, 274 paid and 44
missed. The new controller uses the already fitted **paid** average joint
velocity, not the failed-motion contrast. No classifier or body field is
refitted after any test outcome. There is no fixed home target, stroke tape,
current release ID, simulator ball state, source teacher or extra camera in
the action policy.

At the warning, observed q0 and predicted paid velocity vp define a fixed
endpoint `q* = q0 + .20*vp`, clipped to the known joint and reference-rate
bounds. A 12-control linear path connects q0 to that endpoint. On every
control, current actual encoders and their causal .5-EMA finite-difference
velocity close the loop:

```
reference_rate = vpath + 6*(qpath-qactual) + .25*(vpath-qdot_observed)
next_reference = current_issued_reference + (1/60)*clip(reference_rate)
```

The ordinary motor slew envelope, at most 4.16 rad/s on the five affected
references, and ordinary joint limits apply. The servo **replaces** ordinary
desired references during this early interval rather than adding a contrast
to them. The normal actor and body observer still advance using the actually
issued reference and actual encoders. The gripper follows ordinary control.

The chosen handoff was **early**: first observed incoming y<=-.25 m or 12
controls, whichever comes first. The ordinary strike search starts at
observed y<-.49 m. Neither a later handoff nor a second gain was tested.
Velocity targets are observed gate-to-gate averages, not instantaneous native
velocity labels. Joint-target clipping and rate clipping are retained in the
receipts, not hidden from the attainment measure.

## Physical attainment gate

All three development warnings are known held warnings already used in TT172.
They do not supply new policy-generalization evidence. Six new actual prefixes
ran in alternating stock/servo order from their exact source pregame memories.
Every ordinary action/native prefix and exact warning PV/q/lag reproduced.
Independently acquired actual RGB bytes matched through the first changed
control, as did the incoming far hit, table bounce and upstream receive line.

| Release | Handoff q-target error, stock / servo (rad) | Handoff fitted-velocity error, stock / servo (rad/s) | Paid return, stock / servo |
|---|---:|---:|---:|
| 9230 | .06818 / **.01816** | 3.229 / **.730** | 0 / 0 |
| 15456 | .22054 / **.08745** | 2.058 / **.928** | 0 / 0 |
| 11667 | .19683 / **.09420** | 1.812 / **.728** | 0 / 0 |

The fixed gate required >.005 rad less measured target distance on at least
two of three warnings before new games. All three passed; all three still
missed. This separates actuator/feedback feasibility from a useful action.

## Prechosen independent course, with real online motor credit

The 16 release/seed streams were chosen before development outcomes, excluding
all warning/body training and examination IDs and the original motor practice
IDs. These are new incoming streams on original measured launches; the claim
is independence from these fitted policies, not that no opening recording has
ever appeared elsewhere in the project. The original uniform reach opponent,
original centered arm, exterior-only stereo and normal ready state are intact.

Each point pair begins from the same **actual current treatment motor bank**
and true serial. Both arms run ordinary live reward credit. Only treatment
memory carries to the next pair; baseline is a same-memory counterfactual at
each point, not a separately carried season. The early target field and warning
remain frozen. A first-alert rescue requires an exact shared incoming offer,
an actual own legal payment, and a real legal opponent answer. Complete
post-divergence return totals are also retained, but are not counted as
independent rescued arrivals.

| Original draw release | Stock own returns | Servo own returns | First warning intervention |
|---|---:|---:|---|
| 6537 | 8 | 8 | None; exact protected control |
| 15474 | 0 | 0 | Actual miss, no rescue |
| 3234 | 0 | 0 | None; exact protected control |
| 15777 | 4 | 4 | Actual miss, no rescue |
| 12136 | 2 | 2 | Actual miss, no rescue |
| 4875 | 8 | 8 | None; exact protected control |
| 3477 | 5 | 5 | None; exact protected control |
| 6765 | 0 | 0 | Actual miss, no rescue |
| Total | **27** | **27** | **0 rescues, 0 losses** |

All four no-alert controls preserve every RGB frame, command, event, search,
placement, motor audit and final learned NPZ exactly. The four acted warnings
also preserve the complete raw RGB/command prefix and actual incoming offer
before action. Their actual handoff q separations were .101, .279, .139 and
.205 rad. Their fitted-target errors improved:

| Release | Stock error (rad) | Servo error (rad) |
|---|---:|---:|
| 15474 | .14625 | .06689 |
| 15777 | .47471 | .05784 |
| 12136 | .18831 | .04224 |
| 6765 | .25121 | .04002 |

Neither arm even recorded a blade contact on these four warned offers. Thus
the learned paid-body target did not supply actual interception authority,
despite reliable source parity and demonstrated ability to reach the target.
The fresh warnings were all actual misses, with no false warnings in this
small course; TT172's separate false-warning test is not a substitute for a
false-warning test of this direct servo.

Each arm earned **27** real reward updates and **116** motor fragments during
the fresh course. The serial advanced correctly and treatment memory carried
between games. This demonstrates the normal online late-memory path remained
active. It does **not** demonstrate online improvement of the early policy:
the early field was frozen, and its warned receiving outcomes did not improve.

The cap was 16 alternations per point. Each arm had six natural terminations
and two cap terminations; the two eight-return controls are not completed
natural rallies. The predeclared stop after eight without a paid-and-answered
rescue fired. The unstarted second eight are not counted as failures.

## Cost, scope and reproduction

| Stage | Actual 60 Hz controls | CPU seconds | Wall seconds |
|---|---:|---:|---:|
| Six development prefixes | 601 | 17.813 | 83.767 |
| Sixteen fresh point executions, eight pairs | 6607 | 188.300 | 708.000 |
| Total | **7208** | **206.113** | **791.767** |

One native worker ran at **nice 3**. Costs include actual replays and both arms;
stage clocks include actor/camera setup within evaluation, but exclude imports
and the zero-native checks. Actual stereo remains 30 simulated Hz, controls
60 simulated Hz, with unchanged solver steps and original physics. Wall times
include the shared-host load; these rates are not wall-rate or hardware-speed
claims. Training reused existing actual TT160 receipts with zero new training
plant steps. TT172's separate costs are documented in its own archive.

The native fresh gate also had fixed 450 CPU / 1800 wall-second pre-pair bounds;
neither caused this stop. The only pre-native schema amendment retained known
cold payments/adverse outcomes when a table-bounce receipt is absent. It
changed no action, classifier, target, parameter, draw or gate, and preceded
all fresh controls.

```
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
python -m scripts.experimental.tt177_report
```

This independently recomputes source hashes, target/velocity attainment,
prefix and incoming equality, current-bank carry, all first-alert outcomes,
protected controls, clocks and totals without a plant step. Full public
observation/action/native referee receipts, raw frame hashes and each actual
learned motor bank are retained. Sources remain opt-in and do not alter an
ordinary runner or active policy.

The useful boundary is concrete: observationally learned successful future
body states can be tracked accurately, yet that tracking alone did not rescue
these real misses. Further warning accuracy or servo tuning is not supported
as the missing return skill by this experiment.
