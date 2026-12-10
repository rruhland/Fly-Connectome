# TT573: new direct motor effects, then learning which effect to use

The fixed new movement family adds real physical capability. On five ordinary
received balls that all three previous laws missed, two can now earn a legal,
physically answered return and the next ordinary return. The first fitted
chooser selects neither repair and loses one of four previously paid controls.
These are different results: best tested action is **not** the learned policy.

## First physical pass (complete)

Ten disjoint practice releases received all 13 fixed options: five previously
uncovered short faults, one available lateral long fault, and four paid-and-
followed controls. Four of the six faults have an actual new paid-and-followed
option (8854, 13647, 8431, 4233), covering both widths. All successful **and**
failed signed trials remain in `practice-XX-KK.json.gz`.

The five held ordinary failures were fixed before practice: 15222, 8156, 9487,
11610, 13731. Four other held paid controls were 6431, 4864, 9913, 5020. The
fixed forest first chose one option on every held state; the remaining options
were then physically tested only on the five faults for a separate capacity
endpoint. No held result refits the chooser or enters expanded practice.

| Held endpoint | Actual result |
| --- | --- |
| New family can repair an ordinary fault | 2/5 |
| Frozen chooser repairs an ordinary fault | 0/5 |
| Frozen chooser keeps paid control + next return | 3/4 |
| Lost paid control | 9913 |
| 15222 physical repair | side−, then real next return |
| 8156 physical repair | push/lift−, then real next return |

The two repairs and the loss were independently reissued from the original
serve using only recorded signed commands. Events, placements, and current/
following awards match exactly. The three replays contain 774 controls and
6,191 CAD clearance samples, with zero penetrations, including terminal checks.
These proofs use neither a near actor nor camera estimates to regenerate the
actions. `signed-witness.json` contains the evidence. Root-owned independent
replays, if present, are separate artifacts.

All 203 first-stage actual suffixes are scorable and share verified original
incoming states. Six additional zero suffixes prove worker-local restoration;
old TT571 zeros also reproduce signed actions, public observations, events,
placements, and rewards. The suffixes contain 17,976 actual controls, plus 243
duplicate proof controls. Main workers charge **275.876 CPU seconds** including
all real prefixes, suffixes, proofs, cameras, feedback and serialization. Their
summed concurrent wall occupancy is 293.155 seconds. Independent signed proofs
add 12.034 CPU / 14.021 wall seconds. Offline fitting is additional; these are
practice costs, not cheap deployment timings or a new full-game score.

## What the actuator actually learns and reads

`tt573_motor_practice.Motor` reads current standard 30 Hz stereo ball fit,
60 Hz measured encoders, actual actuator reference, the previous measured
encoders, and the current TT553 signed command. An existing public RGB body
calibration and actually measured encoder response map calibrated requests for
forward/lift/face/lateral effects into current joint space. At the real public
phase-zero cue, the two old direct-law changes span at most two joint axes; the
new requests are projected into the remaining space. The fixed L2 signed
correction budget is .50, with both signs, pure axes and two coupled axes.
Normal hardware clipping and reference slew still apply. A smooth public
ball-to-mapped-blade closure envelope acts continuously; observed outward ball
motion returns control to TT553. There is no future trajectory, planner,
stored stroke, target landing, seed, release, width or native-contact trigger.

The request names describe calibration intents, not isolated achieved effects:
push+ does **not** always increase actual forward ball speed. Clipping can
break command orthogonality, and later baseline feedback also changes. Each
trial retains effective actual commands and achieved encoders. The causal
claim is the physically tested coupled direct movement and its true result.
Native contact/flight fields are audit only. Later **public** outgoing fits are
separately retained; their sampling phase differs from impact and they must be
compared optical-to-optical.

The first chooser is fixed ExtraTrees paired-advantage regression: 256 trees,
depth 7, minimum leaf 3, seed 5731901; no backpropagation or parameter sweep.
It sees a causal 27-axis public cue, requested intent, and its current feasible
calibrated correction, never the later realized effect. Actual current gain/
loss is primary; .4 following gain/loss is used only when both current shots
pay and both later balls are actually offered. All trial outcomes are retained.
Zero has exact predicted advantage zero; the largest positive prediction is
selected, otherwise zero. Whole-release omission finds three practice repairs
and one paid loss; it does not establish generalization. Serialized JSON trees
match scikit-learn predictions within 1e-12. Fitting used scikit-learn 1.10.0;
native control uses the explicit JSON readout.

## Expanded course (preassigned; acquisition and frozen exam in progress)

`expanded-protocol.json` seals **64 new distinct actual games and target
releases**, excluding all nine held states and all earlier TT571 matched roots:
16 genuinely paid deep approaches with a following payment, 16 actual faults,
and 32 remaining ordinary approaches picked without their eventual outcome.
Each stratum is balanced by assigned width for acquisition, but width is never
a policy input. The course contains 23 recent actually attained TT575 pupil
states and 41 ordinary TT553 states. Scarce successful deep states are reserved
first; the remaining ordinary sample is not claimed to be a fresh population
sample. All 13 unchanged options are tested on every reachable root, including
full paired harms and current ties with different actual following outcomes.

The source trajectory is replayed exactly up to the attained public cue; its
new actual TT553 suffix is the paired comparator even when the source policy
was another learner. One real prefix is paid per root. Full public observations,
base/issued controls, options, and official rewards are saved in
`expanded/acq-NNN-KK.json.gz`; hidden events/placements remain audit-only.
The separate TT579 readout consumes the same acquisition, without duplicate
physics. Neither learner may consume the nine prior held outcomes.

The same protocol reserves 24 genuinely unused full continuous starts and 16
legitimate win-carry reserves, plus all 12 older whole skill continuations.
`whole-game-protocol.json` fixes autonomous frozen assessment with ordinary
TT553 and the two independently developed readouts. A candidate must first
have a defined final frozen checkpoint; an unqualified auxiliary readout need
not consume native budget. All enrolled games for each admitted candidate run
to natural end or disclosed native cap. Parent-approved ordinary stock controls
run on idle cores 3/4 during practice; their outcomes never train a candidate.
Point-end branchless online carry would be a separate future comparison.

## Reproduction

Run from repository root with `PYTHONPATH=.:src`, `MUJOCO_GL=egl`,
`PYOPENGL_PLATFORM=egl`, and BLAS/OpenMP/LP threads set to 1, using the project
environment `/workspace/Fly-Connectome/.venv/bin/python`. Each physical worker
is nice 5 on one assigned core. Existing sealed protocols reject source or
checkpoint changes; do not regenerate a fit over saved native evidence.

Initial sealed steps were `tt573_motor_practice seal/practice`,
`tt573_effect_choice fit/play`, `tt573_signed_witness`, and `tt573_report`.
Expanded acquisition uses `tt573_expanded_course seal/play --core C --part P
--parts 3`. Three workers take parts 0, 1, 2 on cores 0, 1, 2.
`tt573_fit_expanded` fits only when the declared acquisition is complete.
`tt573_whole_games` owns the shared full-game evaluator and natural carry.
All modules are under `scripts/experimental/`. The machine-readable
`first-stage-results.json` is the first-stage summary; it is not an expanded
or full-game outcome.
