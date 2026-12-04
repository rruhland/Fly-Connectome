# TT480: observed-body transition distillation

The completed pupil is **not promoted**. Two real coached points and a scheduled
readout update learned one new, independently replayed fresh opening, but did
not produce a stronger general direct arm or preserve earlier competence.
All assigned frozen points were assessed, including failures and missing feeds.

| Frozen complete native starts | TT458 | Initial transition pupil | After on-policy coaching |
| --- | ---: | ---: | ---: |
|8 fresh: legal / actual deliveries |4/10 |1/7 |3/9 |
|8 fresh: powered answers |4 |1 |3 |
|8 fresh: median / zero-return points |0 /6 |0 /7 |0 /7 |
|4 retention: legal / actual deliveries |10/14 |4/8 |4/8 |
|4 retention: powered answers |10 |4 |4 |
|4 retention: median / zero-return points |3 /1 |.5 /2 |0 /3 |

The initial direct actor returned 2/2 powered balls on
teacher source 11820 and 0 on 8524, versus TT458's 5 and 1. The final pupil scored 1
and 0 on these source replays. Neither source is independent assessment. An
exact 256-command teacher replay had bitwise-identical public ball, encoder and
reference observations and event prefix. The native failure is therefore a real
closed-loop learning failure, not a detected command-unit or replay mismatch.

The first on-policy coached point 6608 reached the original 24,000-control timeout
with 251 genuine legal returns and 250 physically powered answers. These counts
are censored lower bounds and assisted experience, not student competence. The
expert issued 9,630 commands; 9,607 materially changed the student's simultaneous
proposal by more than .05 on a signed joint axis. There are 8,375 actual six-command
expert-owned transition targets. The expert versus shadow-student command RMS
was .313. The second unchanged coached point 5584 completed naturally with 91
legal, powered answers. Total assisted acquisition was 342 legal/341 powered,
not 342 successful autonomous pupil returns.

Before examining either practice outcome, the parent amended the resource plan
to the **first two unchanged full coached points**, then their first-block model
update, and **all eight fresh plus four retention starts regardless of scores**.
The original plan had four coached points and a source-dependent extension. The
amendment avoids spending all available compute on long assisted rallies or
selecting an endpoint by apparent success. No active point is interrupted. A
filesystem watcher used the existing between-point guard after both complete
receipts to stop the old four-point worker only after its first block update.
This operational transition and the original executed source/protocol are saved.
The first scheduled block was the only endpoint: no successful checkpoint was
selected. All eight fresh and four retention starts ran for all three roles,
even though source replay performance declined.

## Controller and training data

Execution at 60 Hz consists of two fixed nonlinear feature maps and fitted linear
readouts. The first predicts actual six-control attained joint displacement and
velocity; the second maps that desired body transition and present body feedback
to one continuous signed joint-reference increment. The fixed feature widths
are 768 and 384, with ridge .20. Only the readout weights learn; there is no
backpropagation. The actor has full native action authority.

Inputs are the ordinary 30 Hz stereo-derived six-field ball state (causally
advanced by the original tracker at 60 Hz), current 60 Hz joint encoders, backward
joint velocity, servo-reference error, previous actually issued increment,
short public ball history and missing-observation flags. The model never reads
an opponent state, goal, seed, release ID, native impact phase, teacher forecast,
body simulation, action library or stored stroke programme. Its only initial
phase rule holds neutral until the first publicly observed inward ball, preserving
the unstruck initial feeding trajectory. Thereafter the learned feedback acts
throughout receiving and recovery. Hardware rails and increments are verified
against the actual installed native interface.

For current control t, the supervised body target is
`[(q[t+6]-q[t])/.15, qdot[t+6]/4]`. These are later **observed encoder states**,
not planner-predicted attainment. The inverse learns the physically issued
normalized `u[t]` from that observed target plus current q, qdot, reference lag
and previous issued increment. At runtime the desired reference integrates as
`ref_next=clip(ref+stride*u,lo,hi)`, exactly the teacher/native convention.

The initial fit includes every available TT476 teacher tape at sealing:6668,
11820,4268,2988 and8524. Those five actual starting points supplied 223 legal,
powered returns, including 48, 61 and 112-return points. They are not 223 independent
release measurements. Every actual transition, including failed endings and
recovery, is retained. Teacher_ref/base_ref forecasts in the source file are not
features or targets. Later TT476 tapes were not silently appended to the initial
checkpoint, and the whole TT476 assignment is excluded from new frozen draws.

With the entire 61-return 2988 point withheld for observational development,
inverse command RMS was .187 and composed body-target/inverse RMS .229. Attained
six-tick displacement error was .0415rad and velocity error .764rad/s. This is
teacher-state prediction, not proof of native skill. Final initial weights then
used all five sealed points. Offline fitting cost 3.95 CPU seconds.

On-policy practice lets the pupil issue the first six public-inbound controls
of each receive; the actual expert then owns incoming until the public outward
reversal. The student owns outward/recovery. Thus the expert corrects postures
and references actually caused by student commands. All student-caused faults
remain in the physical receipt. The actor update uses only windows of six
consecutive **actually expert-issued** commands and their observed attainment;
the motor inverse may use every actual transition. The initial examples are
retained and normalization/random features stay fixed. No unissued nominal
teacher prediction becomes a successful action label.

This follows the covariate-shift motivation of
[Ross, Gordon and Bagnell (AISTATS2011)](https://proceedings.mlr.press/v15/ross11a.html):
the learner's earlier actions alter its later observations. The actual intervention
schedule here is not the original DAgger algorithm, and no theoretical performance
guarantee is claimed.

## Files and execution

The sealed initial fit is [fit.protocol.json](fit.protocol.json), initial weights
[initial.npz](initial.npz), and measurements [initial-fit.json](initial-fit.json).
The native allocation/protocol retains every source, practice, fresh and
retention card. Source diagnostics are training/replay evidence. Old TT458
retention starts are freshly paired under TT463; their old opponent scores are
not reused. This course remains against its sealed TT463 far actor even though
later work has qualified TT478.

The first practice launch stopped with zero new native controls because the
shared TT476 file's reporting code changed. The original protocol and executed
runner are retained. The amendment pins only the actually used helper ASTs,
verified identical to checked-in worker/policy callables, rather than unrelated
report bytes. No actor, training target, assignment or control parameter changed.

One nice 5 native worker uses core 0. Actual fixed-step simulated time is 1/60 s per
control; CPU and wall time are separate measurements. The 256-control parity
prefix cost 3.88 CPU seconds, the two initial source pupil points 5.55 CPU seconds,
and the first coached native timeout 637.16 CPU seconds. All assisted counts and
time censoring remain explicit. Initial public receipt replay independently
reconstructed every direct decision bitwise, with no new game, step or render.
The complete campaign used 40,021 actual control steps,1,007.62 worker CPU seconds
and1,109.76 wall seconds, including both source diagnostics, coaching and all
frozen comparisons. The coach refit cost 2.66 CPU seconds inside that worker clock.
The initial offline fit's 3.95 CPU seconds are separate. Across the 12 final pupil
exam points, post-camera direct decision cost was about .216 ms CPU per control;
the whole physical/camera process cost about 17.0 ms CPU per control. There were
zero near candidate searches during every frozen pupil assessment. No worker
remains active.

Stable pupil API:

```python
from scripts.experimental.tt480_transition_actor import Player
pupil = Player(checkpoint_path)
pupil.reset()  # new point
u = pupil.command(public_ball_or_none, q, actual_reference, stride, lo, hi)
```

The tested final checkpoint is [block-1.npz](block-1.npz), SHA256
`51362ef5959b2325bad68627b57bae121b6adc2e1905c547ce97c26007bb7db3`.
Actor labels grew 21,883→33,306 and inverse labels 21,883→54,672. The 13,138
actually expert-owned controls are not counted as independent releases. Both maps retained
their original normalization/projection/offset arrays bitwise; only readout
weights changed. [block-1-update.json](block-1-update.json) and
[results.json](results.json) retain the learning and physical comparison.

## What actually transferred and what was lost

Fresh 10384 changed from an initial-pupil miss to 3 legal, powered returns after
coaching. Its first native far strike, departure and near bounce match exactly,
and the first changed joint command is at control 40. An independent native
signed-command reissue reproduced initial 0 versus final 3 with exact events and
placements. Native CAD monitoring found zero penetrations across 871 and 3,046
samples. This selected verification is not a new independent performance draw;
its 490 controls cost 7.19 CPU / 8.02 wall seconds separately. The existing TT458 already
returned the same first ball and scored 1 on its subsequent different path, so
this is a true learning gain over the initial pupil, not a newly repaired
TT458 opening.

The update lost previously paid exact openings 4992 and 12502. Retention 11942
improved 3→4, but both policies paid their common opening and generated different
later balls. There was no same-incoming rescue over TT458; retention 12550 and
14630 lost its previously paid exact first arrivals. Thus the small total gain
from initial 5 to final 7 over 12 points does not establish broad competence or
retention. No pupil reached five returns in these fixed frozen panels.

Ten of 12 assigned starts had playable first balls in all roles; two fresh far
failures had identical command tapes and are kept separately. Nine first-arrival
fingerprints match strictly. On 13072, the far strike/departure are identical but
the later bounce differs by 1.3e−13 m/s and ~1.4e−11 rad/s after different near
commands. The strict complete fingerprint rejects that case; no tolerance was
relaxed to claim an exact rescue/loss. Across all source/practice/frozen pupil
receipts, a public-only replay reconstructed 37,133 actual/shadow commands across
30 runs **bitwise**, from x/q/actual reference only.

The outcome motivates a different distribution test, not a larger claim from
teacher-forced fit. These two long points contain many expert-induced subsequent
arrivals. Also, a six-step endpoint/velocity does not uniquely determine the
first command when five subsequent commands can compensate; the inverse's
observational fit is not proof that it supplies robust corrective feedback.
Neither explanation was isolated by an additional native ablation here. All
original training examples were retained, yet closed-loop skills were still
lost. No feature, gain, horizon or checkpoint sweep followed the negative result.

## Reproduce the completed evidence

Use the saved immutable allocation and amended native protocol; do not regenerate
an outcome-dependent cohort. Native `source`, `practice` and `exam` modes preserve
completed receipts. The historical protocol/source versions document the parent
amendment and zero-step pin rejection. Reporting and public replay add no new
physics or images:

```sh
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt480_course_report
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt480_public_replay
```

The gain's physical verification is in
[gain-native-witness.json](gain-native-witness.json). Full failed and successful
native tapes are retained under `source/`, `practice/` and `exam/`.
