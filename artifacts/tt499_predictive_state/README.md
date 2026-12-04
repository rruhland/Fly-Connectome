# TT499: predictive body state is not yet useful motor direction

Stop at the fixed archive gate. Neither recurrent controller meets the
predeclared 15% reduction in strong opposite-direction errors. No new games,
images or reward trials were run, and there was no rank/width/gain sweep.

| Release-excluded diagnostic | TT487 | Future commands only | Commands + achieved encoders |
|---|---:|---:|---:|
| Paid final-eight command RMS | .4252 | .3947 | .3939 |
| Strong wrong-direction axes | 2,166 | 2,149 | 2,153 |
| Fraction of 10,560 strong axes | 20.51% | 20.35% | 20.39% |
| Reduction in wrong-direction count | — | 0.78% | 0.60% |
| Whole-inward command RMS | .3415 | .3281 | .3292 |
| Whole-inward wrong-direction axes | 1,721 | 1,914 | 1,829 |

All three roles use exactly the same 3,328 sampled paid-final-eight clocks,
3,990 whole-inward clocks, four whole-release-excluded folds and original
public key bank. The TT487 baseline reproduces TT496's 2,166 strong-direction
errors on these contact-window clocks. RMS above is pooled over clocks/axes;
TT496 also reports an unweighted average of per-release RMS, a different
aggregation. Strong means actual command magnitude above .13, with wrong
direction defined by predicted × actual below −.013. Physical contact data
defines only the diagnostic final-eight mask and is never a training feature
or target.

Encoder supervision helps represent future body motion. On held inward
windows, averaging each release's RMS, the information decoded from the
estimated recurrent state improves from .0581 to .0382 rad for future encoder
displacement and from 1.120 to .912 rad/s for velocity. Future-command RMS
changes from .3475 to .3503. Thus the body information is learned, but it does
not improve the current command-direction errors versus the matched-size
command-only controller. Smaller mean command error alone is not the gate.

## Fixed causal construction

All 117,026 actually issued clocks from all twelve TT476 teacher points are
available; every fold excludes three entire releases. The very long points
are not treated as independent releases. No held trajectory enters training
normalization, projection fitting, observer fitting or action fitting.

The observer has twelve continuous state coordinates. At training only,
future targets contain the next five actually executed signed five-axis
commands, including the present command. The encoder role additionally
receives actual measured displacements and velocities two and five clocks
later. Displacements scale by .15 rad and velocity by 4 rad/s; target columns
are standardized on training data only. A reduced-rank past-to-future
regression identifies the twelve most predictable state directions. Its past
input contains the current public key, two/five-clock changes, and strictly
preceding executed commands. There is no teacher plan or candidate identity.

A separate least-squares observer learns those state directions from the
current public observation and previous control. Its recurrent matrix is
projected to operator norm at most .98. An independently fitted current-action
readout receives the causal estimated state, current public key and previous
command. It adds one signed command correction to the exact learned base
field. The observer uses 64 fixed tanh features; the action readout uses 256.
Both roles have the same feature counts, rank, seeds, ridge .20, action
targets, weights, actuator clipping and original base. The only target
difference is the added achieved-encoder supervision of the predictive state.

Using row-vector notation, deployment is:

```
h[t] = h[t-1] A + phi(public_key[t]) B + u[t-1] C
u[t] = clip(u_base[t] + W psi(public_key[t], h[t], u[t-1]))
```

The previous control is the pupil's final clipped output, which a live caller
must issue unchanged. It is not an expert suggestion or a stored training
command. The controller maintains only its continuous state, normal public
observation history and previous output. It emits one current command; there
is no future command queue, stroke library, hidden-state input, near planner,
nominal rollout, or backpropagation. The unchanged initial feed is protected
until the first actually observed inward motion; later behavior uses the
learned controller. This condition was specified before the gate ran.

This differs from TT480's separately learned six-clock endpoint inverse,
TT485's teacher-started completion, TT486's discrete sticky mode heads, and
TT496's reranking of current-target neighbors by past observation similarity.
It does not explain the teacher's skill through the identity of an old warm
plan. TT500 separately found that fresh current choices can retain substantial
teacher capacity without warm-selected candidates.

## Limits and audit

The offline camera, encoder and reference trajectories are the teacher's.
The main diagnostic observer runs causally from zero state with the previous
actually issued **teacher** control; it never receives its true future state.
That does not make the body trajectory an autonomous student roll-in.
Runtime timing and the separate state audit feed back the learner's own
computed output on the same archived sensor trajectory; those commands were
not physically executed. No autonomous student score is claimed.

Scalar public-controller calls cost .140 ms/control for command-only and
.123 ms/control with encoder supervision on 1,000 held archived observations.
These are inference CPU measurements, not full game cost or physical skill.
The diagnostic used one nice-5 core-0 process and 25.66 CPU / 26.64 wall
seconds, including loading the original arena solely to obtain the static
installed actuator limits. There were zero new controlled game transitions,
renders or earned returns. This cost excludes the prior teacher-data course.

The state audit checks independent save/load/reset reproduction and the exact
temporal update equation. It explicitly distinguishes the pupil's previous
computed command from the archived teacher command and verifies their
different contribution through the learned control-input matrix. All checks
use existing public observations; no expert is constructed. The code/source
and teacher/model hashes are sealed in `protocol.json`; all eight fold
checkpoints, complete per-release errors, and runtime measurements are kept.
The two identical-checkpoint audit invocations used another 1.60 CPU seconds;
the repeat clarified that returned commands were computed rather than
physically issued, and reproduced the same action/state hashes.

The result falsifies this fixed predictive-state construction as the next
native controller. It does not establish that achieved body information is
unavailable, or that every recurrent architecture would fail. A more specific
next question is whether multiple currently considered motor choices teach a
useful action effect or admissible set, including rejected alternatives;
this experiment does not contain those labels.

```sh
python -m scripts.experimental.tt499_predictive_fit seal
python -m scripts.experimental.tt499_predictive_fit grade
python -m scripts.experimental.tt499_state_audit
```

Use the pinned project Python environment, `PYTHONPATH=.:src`, EGL for the
static geometry initialization, and single-thread BLAS/OpenMP. Source changes
after sealing reject a rerun. There is no conditional native run because
neither fixed model passed the direction criterion.
