# TT488: shadow coaching on autonomous roll-ins

The scheduled final controller improves total returns, but does not improve
reliability on the new qualified-opponent panel. Keep this endpoint as a
measured learning result; do not promote it as an unconditional replacement.
The expert never actuated during training or the frozen assessment.

| Course | Controller | Legal | Physically answered | Median per start | Zero-return starts |
|---|---|---:|---:|---:|---:|
| 12 new TT478 full streaks | Raw learned base | 23 | 23 | 0 | 7 |
| Same new starts | Initial TT487 residual | 47 | 47 | 3.5 | 2 |
| Same new starts | Final TT488 residual | 59 | 58 | 2 | 4 |
| 24 old original-opponent points | Raw learned base | 82 | 81 | 2.5 | 7 |
| Same old starts | Initial TT487 residual | 76 | 76 | 2 | 6 |
| Same old starts | Final TT488 residual | 147 | 140 | 4 | 5 |

The two panels use different opponents and point/streak rules. Do not pool
them. The new panel has 12 starting releases and 13 final-controller native
points: its one winner continues into an actually played next point. No result
is assigned to an unplayed future delivery. All new full streaks finished
naturally. The old panel has 21 playable first arrivals and three unplayed
feeds under all three controllers; the zero counts above retain all 24 slots.
Its raw/initial baselines are pinned actual TT489 receipts, reused after a
complete native command/event/placement parity check.

The new final controller lengthens four streaks, shortens five and ties three.
On 9352 and 5688 it changes 5 returns into 20 and 18 respectively; raw earns
zero on both. These are real autonomous full-streak gains on previously
unseen releases, not 38 independent starting balls. All 20 and 18 shots were
physically answered. They do not demonstrate a rescue of an identical later
incoming miss: the controllers change earlier returns and hence later balls.
All 12 first arrivals match exactly. There are no strict identical-incoming
rescues in this new panel, and two first-arrival losses (14776: 8→0; 8968: 1→0).
First-arrival success falls from 10/12 to 8/12.

On the old panel the final controller improves 12 starts, shortens four and
ties eight. All 21 playable first arrivals match. There is one strict
identical-incoming rescue, 12353: 0→3 legal and answered shots. The largest
gain is 6497: 1→38, with all 38 physically answered. These older public
assessment starts were not used in the new coaching course or checkpoint
selection. They are retention evidence, not newly sealed releases.

## What changes during learning

TT480's assisted practice sampled many balls caused by expert strokes. Here
the student alone generates all live trajectories. There are three chronological
blocks of eight different TT478 starts, each limited to 480 controls (8 simulated
seconds). After each block, every new shadow label is appended to the original
TT487 bank. All 117,026 original rows remain bitwise unchanged; the final bank
has 117,665 rows. Assessment always uses bank 3, never a score-selected bank.

The base learned field and TT487 actuator semantics are unchanged. At every
60 Hz command, the policy receives the ordinary causal six-axis stereo ball
fit or its normal missing-data marker, actual joint encoders, and the issued
reference. The public observation key has 27 components: TT483's 22-dimensional
ball/body/history representation and `(base_ref[:5] - ref[:5]) / .28`. The
unchanged local affine rule uses 60 neighbors, inverse-square distance weights,
covariance regularization .035, and clips its five-dimensional residual to the
local target range. The reference plus residual becomes the same bounded
signed continuous joint command as TT487. The sixth actuator keeps its
existing base behavior. There is no backpropagation.

During acquisition only, the frozen expert is queried at actual 30 Hz inward
camera exposures with `vy < -.9`, `-1.62 < y < -.49`, `z > .77`, at most 64
queries per point. Each query starts a fresh nominal plan from the pupil's
actual public ball fit, encoders and reference. The stored target is the
expert's instantaneous desired joint reference minus the unchanged learned
base reference. It is not a next-body-state inverse target or a stroke label.
Unissued plans are cleared so they cannot assume execution of a previous
unissued suggestion. All labels, including zero residuals, are retained.

The 24 autonomous windows earned 50 legal / 47 answered returns over 7,148
controls. Seven windows ended at the administrative cap, which is recorded as
censoring. The expert supplied 639 **unissued, unvalidated** targets, including
163 zero residuals. These are not 639 successful actions or reward labels.
No expert command was issued in any training window. Final native assessment
does not construct the near expert and records zero near searches/interventions.
The policy receives no release ID, seed, opponent target, simulator state,
future observation or expert prediction. Evaluation-only native placements
are used solely for scoring and matched-arrival audits.

## Physical and provenance checks

- Shadow-on, shadow-off and the original TT487 receipt on 10151 reproduce all
  commands, events and placements exactly: 12 returns in each, 64 unissued
  shadow queries and zero expert controls.
- The first old retention point (14577) reproduces the original TT489 initial
  controller's commands, events and placements exactly.
- Every shadow query verifies that live physical time/encoders remain
  unchanged, that the pupil's already-selected command remains unchanged, and
  that the independently reconstructed public base equals its original value.
  The expert's learned priors remain frozen.
- Separate native/CAD action-only reissues verify the 20-, 18- and 38-answer
  trajectories with exact events/placements and no geometric penetration.
  The old 12353 initial/final pair is also reissued independently. These are
  selected verification replays, not additional independent performance draws.
- Two first chronological opening misses with a material shadow suggestion
  (9928, 10648) receive separately tested six-command expert corrections. Their
  prepatch commands and actual incoming balls match, and their first issued
  correction exactly equals the original unissued suggestion. Both remain
  0→0. One changes the faulty departure; the other changes body commands without
  changing ball events. These assisted branches are excluded from fitting and
  autonomous results. A shadow label is not evidence that its short execution
  would rescue the ball.

The frozen protocol predates acquisition. A documented zero-step amendment
after parity allows only the separately declared six-command validation branch
and retaining the original bank if a block obtains no queries. No inference,
sampling, query budget, targets or cohort changed. A failed source-pin preflight
and an initial overly broad exclusion inventory cost zero native controls.

## Cost and reproduction

Native work used one nice-5 core-0 worker. Ordinary fixed stereo frames are
384×288 at 30 Hz; measured joint feedback and signed commands run at 60 Hz,
with eight physical integration steps per control. A capped practice window
is eight simulated seconds, not eight wall seconds. No changed ball, cameras,
physics or opponent state is exposed to the student.

The training worker used 267.66 CPU / 271.51 wall seconds, including 143.02 CPU
seconds in queried expert steps (146.11 including expert observation). Parity,
training and full assessment worker segments total 814.84 CPU / 828.45 wall
seconds; the small failed zero-native preflight is included. These costs exclude
the earlier construction of the initial TT487 bank and original TT489 baseline
receipts. Additional six-command validation costs 7.57 native CPU seconds.
Independent native/CAD verification is separately charged in
`native-gain-witness.json`. Main worker clocks include setup and persistence;
the separate validation/witness receipts expose their narrower cost scopes.

On the fresh assessment the residual actor itself costs about 0.55 ms per
60 Hz command, versus 0.59 ms for the initial residual and 0.13 ms for raw
(measured CPU, no inference speed claim from this small difference). Forward
planning is absent from deployment. Preserving old rows does not preserve the
old action function: new neighbors can alter already competent responses,
as the fresh losses demonstrate. This course improves some acquired behavior,
but unvalidated shadow aggregation alone does not meet protective retention
on unfamiliar TT478 arrivals.

`protocol.json` pins source, models, rosters, actual baseline tapes and helper
ASTs. `results.json` contains per-start scores, first/later opportunities,
strict matched-arrival results, fault classes and costs. Complete public
observations, issued actions and unissued query provenance are preserved in
the compressed native receipts. Source entry points are:

```sh
python -m scripts.experimental.tt488_shadow_course seal
python -m scripts.experimental.tt488_shadow_course parity
python -m scripts.experimental.tt488_shadow_course train
python -m scripts.experimental.tt488_shadow_course eval
python -m scripts.experimental.tt488_shadow_validation
python -m scripts.experimental.tt488_native_witness
python -m scripts.experimental.tt488_shadow_report
```

Run native stages with EGL, single-thread BLAS/OpenMP and `PYTHONPATH=.:src`
in the pinned project environment. Existing stage receipts are resumable;
source/checkpoint mismatches reject execution rather than silently refit.
