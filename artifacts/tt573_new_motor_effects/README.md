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

## Expanded course (complete)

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

All 64 roots reached the public cue and all **832** actual branches completed
and were scorable. Newly actual zero paid on 40 roots and missed 24; a new
action can repair **15/24**, with a following payment on 14. In the 32 ordinary
roots specifically, zero missed nine and a new action repairs six. This broad
coverage includes both widths. Conversely **24/40** paid roots can be spoiled
by at least one option. Thus actual negative labels matter; capability alone
cannot license replacing a competent stroke. Every root has 13 distinct
first-five-command sequences, and the median maximum achieved five-tick
encoder difference is .0743 rad L2. These are actual movements, not duplicate
nominal requests after clipping. `expanded-results.json` retains every sign,
gain/loss and current tie with differing following outcome.

Acquisition used 95,414 suffix controls, 16,852 original-prefix controls, and
480 duplicate proof controls. It cost 1,160.016 CPU seconds including cameras,
physics, feedback and serialization; summed worker wall was 1,209.159 seconds
and the longest of the three concurrent workers took 428.164 seconds. The
fixed final forest trained on all 962 actual labels from 74 roots (initial ten
plus new 64). It used 11.817 CPU / 11.864 wall seconds. Cached public feature
preprocessing is exactly equal to the first readout; JSON predictions agree
with the fitted forest within 7.8e-16. No prior nine-held or exam data entered
that fit. Final endpoint: `frozen-endpoints.json`, sealed before candidate play.

## Autonomous full-game result (complete; do not promote)

| Complete assigned streaks | TT553 | Trained choice |
| --- | ---: | ---: |
| Fresh 24: total returns | 84 | 108 |
| Fresh median | 2 | 1 |
| Fresh zero streaks | 6 | 7 |
| Fresh streaks reaching five | 4 | 7 |
| Fresh compact total / median | 26 / 2 | 80 / 2.5 |
| Fresh lateral total / median | 58 / 1.5 | 28 / 1 |
| Old 12: total returns | 161 | 64 |
| Old median | 9 | 5.5 |
| Old zero streaks | 0 | 1 |
| Former 53 / 19 skills | 53 / 19 | 2 / 7 |

All 24 fresh starts and all 12 old continuations finished naturally, with no
native cap or replacement. Fresh pairs are 9 better, 7 worse, 8 tied. Old
pairs are 4 better, 7 worse, 1 tied. A strict shared-incoming opening is newly
paid on 3184 (0→2) and lost on 12719 (8→0). The best new actual point is 28
powered returns on 9163, against stock two. Improved aggregate fresh count
does not satisfy the goal when median, zeros and old skill regress.

Twenty-three fresh first incoming packets match bit for bit. On 9959 the
packet hash differs after the first changed actuator at clock 62: the largest
numeric difference is 6.83e-12 in bounce spin (velocity <7.1e-13; position
<1.5e-15). Original shot and card are exactly equal. This remains a separately
reported 2→0 whole-stream regression and is excluded from the strict exact-
incoming opening comparison. `incoming-rounding-audit.json` preserves that
distinction; numeric proximity is not renamed bit equality.

The 3184 gain, 28-return 9163 point, both opening losses, and 53→2 old loss
were independently reissued using only recorded signed actions, including
their original legitimate carry points. All referee/placement/stream counts
match, with zero penetrations in 28,119 sampled CAD checks plus terminal
checks. Those five proofs contain 3,517 controls and cost 35.825 CPU / 37.517
wall seconds. These are outcome-selected validation witnesses, not new exams.

The new stock controls used 107.962 worker CPU seconds; the 36 candidate
streaks used 221.256. Point-only CPU averages are 9.54 ms/control for stock
fresh and 10.02 ms/control for trained fresh; whole-loop work includes actual
pixels, physics and joint output. Logged worker wall and full point costs are
retained. Historical 12-old stock scores are reused verified baselines, not
counted as newly acquired compute. The unqualified TT579 effect model is
explicitly **not run**, rather than scored as zero: its final 64-root preflight
ties zero policy and provides no observed improvement. There is no sign,
threshold, forest or held-result sweep after this frozen assessment.

This establishes a broader teachable direct motor family and real novel
returns, but **fails as a reliable whole-game policy**. More actual matched
practice did not by itself solve choosing changes that retain competent play.
No new ordinary controller is enabled by this study.

The measured stages total **1,824.786 CPU seconds** and **173,316 actual
controls**, including paid original prefixes and duplicate/replay proofs. The
initial small chooser fit and cheap reports were not independently timed;
TT579 offline work and root-owned witnesses are separate. The unmeasured
pieces are not represented as zero cost. `tt573_finalize` writes this scope
and the explicit unassessed auxiliary status into `whole-results.json`.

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
Use `tt573_frozen_endpoints` to seal the final primary checkpoint and mark the
auxiliary unqualified; this integration helper uses TT579's `FIT` interface
while preserving the already-run stock evaluator bytes. The older unused
`tt573_whole_games endpoints` helper predates that interface and is superseded.
`tt573_whole_witness` performs the separate signed whole-game proofs.
`tt573_expanded_report` checks all 95,414 aligned public/control suffix records;
`tt573_finalize` rebuilds the complete fixed-course summary and measured costs.
All modules are under `scripts/experimental/`. The machine-readable
`first-stage-results.json` is the first-stage summary; it is not an expanded
or full-game outcome.
