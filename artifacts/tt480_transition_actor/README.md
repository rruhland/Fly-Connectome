# TT480: observed-body transition distillation

This study is in progress. The initial direct actor returned2/2 powered balls on
teacher source11820 and0 on8524, versus TT458's5 and1. It is not promoted. An
exact256-command teacher replay had bitwise-identical public ball, encoder and
reference observations and event prefix. The native failure is therefore a real
closed-loop learning failure, not a detected command-unit or replay mismatch.

The first on-policy coached point6608 reached the original24,000-control timeout
with251 genuine legal returns and250 physically powered answers. These counts
are censored lower bounds and assisted experience, not student competence. The
expert issued9,630 commands;9,607 materially changed the student's simultaneous
proposal by more than .05 on a signed joint axis. There are8,375 actual six-command
expert-owned transition targets. The expert versus shadow-student command RMS
was .313. The second unchanged coached point is running.

Before examining either practice outcome, the parent amended the resource plan
to the **first two unchanged full coached points**, then their first-block model
update, and **all eight fresh plus four retention starts regardless of scores**.
The original plan had four coached points and a source-dependent extension. The
amendment avoids spending all available compute on long assisted rallies or
selecting an endpoint by apparent success. No active point is interrupted. A
filesystem watcher uses the existing between-point guard after both complete
receipts to stop the old four-point worker only after its first block update.
This operational transition and the original executed source/protocol are saved.

## Controller and training data

Execution at60Hz consists of two fixed nonlinear feature maps and fitted linear
readouts. The first predicts actual six-control attained joint displacement and
velocity; the second maps that desired body transition and present body feedback
to one continuous signed joint-reference increment. The fixed feature widths
are768 and384, with ridge .20. Only the readout weights learn; there is no
backpropagation. The actor has full native action authority.

Inputs are the ordinary30Hz stereo-derived six-field ball state (causally
advanced by the original tracker at60Hz), current60Hz joint encoders, backward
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
11820,4268,2988 and8524. Those five actual starting points supplied223 legal,
powered returns, including48,61 and112-return points. They are not223 independent
release measurements. Every actual transition, including failed endings and
recovery, is retained. Teacher_ref/base_ref forecasts in the source file are not
features or targets. Later TT476 tapes were not silently appended to the initial
checkpoint, and the whole TT476 assignment is excluded from new frozen draws.

With the entire61-return2988 point withheld for observational development,
inverse command RMS was .187 and composed body-target/inverse RMS .229. Attained
six-tick displacement error was .0415rad and velocity error .764rad/s. This is
teacher-state prediction, not proof of native skill. Final initial weights then
used all five sealed points. Offline fitting cost3.95CPU seconds.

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

The first practice launch stopped before zero new native controls because the
shared TT476 file's reporting code changed. The original protocol and executed
runner are retained. The amendment pins only the actually used helper ASTs,
verified identical to checked-in worker/policy callables, rather than unrelated
report bytes. No actor, training target, assignment or control parameter changed.

One nice5 native worker uses core0. Actual fixed-step simulated time is1/60s per
control; CPU and wall time are separate measurements. The256-control parity
prefix cost3.88CPU seconds, the two initial source pupil points5.55CPU seconds,
and the first coached native timeout637.16CPU seconds. All assisted counts and
time censoring remain explicit. Initial public receipt replay independently
reconstructed every direct decision bitwise, with no new game, step or render.

Stable pupil API:

```python
from scripts.experimental.tt480_transition_actor import Player
pupil = Player(checkpoint_path)
pupil.reset()  # new point
u = pupil.command(public_ball_or_none, q, actual_reference, stride, lo, hi)
```

Full frozen learning/retention results and the tested final checkpoint will be
added after the parent-amended fixed assessment. Neither an assisted rally nor
a lower teacher-forced command error substitutes for that assessment.
