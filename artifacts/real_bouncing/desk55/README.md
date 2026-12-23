# Desk 55 · Getting the first lift through wrist slack

**Keep the opening change offline.** In 176 independent simulated
drops, a wrist adjustment conditioned on CL694's own commands gave
59 repeat returns versus 56 for Ready. The matched frozen learner
scored 58. The improvement over freezing disappeared when removing
the best drive group. The opening adjustment did not change detection
or delivery time. No physical movement or live motor profile changed.

[All 32 panels](panels.csv) · [Scores](scores.csv) ·
[Paired changes](pairs.csv) · [Affected draws](changes.csv) ·
[Wrist response sweep](wrist.csv)

## How large a first command?

On the four archived attempts, the first issued wrist changes were
−0.18°, +0.35°, −0.26° and +0.62° relative to the loaded reference.
Negative is upward in this pose. In [attempt three](../desk54/README.md)
the second target reached −1.76° at 33 ms. Wrist travel first exceeded
0.2° at 133 ms. Across those short attempts the first command alone
often looked too small to move a joint with substantial slack.

We reran the [Desk 38 fit](../desk38/README.md). Only the third
recording had a sustained lift. Of 8,316 candidate models, 184 had
mean absolute error within 0.044° of the best model on that trace.
These are alternative explanations of one movement. They are neither
independent physical tests nor a probability distribution.

For a drive accelerating from rest with speed limit v and acceleration
a, distance travelled plus braking distance after t seconds is
`t × min(v, a × t)`. Add that drive's dead travel, take the largest
result over the fitted models and round up to an encoder count.
At 1/30 s this yields 15 counts, or 1.319°. The fitted drive parameters
are used offline to derive this single opening size. No evaluation
drive identity enters the learner.

The [isolated target sweep](../../../scripts/bouncing/advance_fit.py)
checks the trajectory from rest through the first 33 ms **after each
drive's queue delay** against the rounded 20-count maximum. The other
columns count models reaching 0.2° upward by elapsed time **including**
the queue delay when the target is held.

| Counts | Degrees | Matched trajectories / 184 | 60 ms | 90 ms | 120 ms | 150 ms |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 0.440 | 37 | 0 | 0 | 30 | 44 |
| 9 | 0.791 | 104 | 0 | 23 | 114 | 128 |
| 14 | 1.231 | 181 | 0 | 40 | 170 | 184 |
| 15 | 1.319 | 184 | 0 | 46 | 170 | 184 |
| 20 | 1.758 | 184 | 0 | 46 | 170 | 184 |

A larger request cannot recover time spent in the queue. A small
encoder displacement also need not mean zero paddle speed at impact.
The models omit effects such as torque saturation and changing grip
under load. This experiment does not identify a real motor setting.

## Intervention

The [projection](../../../scripts/continual/bounce_advance.py) runs
after release, on top of the existing direct CL694 joint increments.
It requires a nonzero motor action, zero pitch weight (the initial
value or a sluggish response) and a local wrist direction that raises
the paddle. It leaves larger upward commands intact. Unlike the earlier
gain multiplier in Desk 38, it can address a weak or downward start.
The next increment discounts only the extra lift supported by the
acknowledged reference. It never reverses the next upward step to
repay the difference. Normal clipping and limits still apply.

The final variant learns one more scalar per attempt. It remembers the
upward component of the second wrist proposal before discounting it.
When the new first proposal is level or downward, it can advance only
what is left of that previous lift after subtracting the current
downward request. Without that evidence it keeps the original direction.
The most recent valid value replaces the older one, including zero.
This state is local to the simulated session. The evaluator checks
the history for each learner separately. It never supplies contact
times, drive labels or hidden ball state to the policy. No backpropagation.

## Results

The [closed-loop evaluator](../../../scripts/bouncing/advance_score.py)
replays recorded camera schedules over two room stills with rendered
ball, grip, shutter blur, varying lighting, delayed joints, readback
noise and constrained lift. Each draw starts at home. We count a repeat
when two active contacts each have upward surface speed over 10 mm/s
and at least 45 mm of rise, followed by a settled return. A triple
requires three such contacts and return. Passive contacts may intervene.

The first two studies forked the completed Ready history before each
draw. The pilot used a response-weighted estimate of dead travel plus
one interval of movement from rest. This averaged 0.449° initially.
Across 96 draws it gained one repeat over Ready's 30. Skipping the
second-step discount gained two. On 80 new draws, Ready scored 29,
the adaptive amount and its no-history version each scored 31,
rotating prior preferences across joints scored 29, a fixed 0.8°
and a braking allowance each scored 32, and the full 1.75° step
before rounding scored 33. We retained the discount to limit extra
requested travel and checked the larger step on fresh draws.

All subsequent studies used independent histories. Each comparison
shares initial conditions, camera clocks and drive parameters within
each draw. The 736 draws include misses. The following comparisons
use different seeds across rows.

| Study | Draws | Ready repeats | Candidate repeats | Gained / lost | Ready / candidate rising at first hit | Ready / candidate triples |
|---|---:|---:|---:|---:|---:|---:|
| Maximum, wrist | 96 | 32 | 36 | 4 / 0 | 40 / 44 | 3 / 5 |
| Maximum, mixed | 96 | 32 | 37 | 5 / 0 | 66 / 72 | 6 / 6 |
| Fitted, wrist | 96 | 35 | 38 | 3 / 0 | 46 / 50 | 6 / 6 |
| Fitted, changed drives | 96 | 25 | 25 | 2 / 2 | 61 / 63 | 4 / 3 |
| Previous proposal, wrist | 96 | 37 | 39 | 2 / 0 | 45 / 47 | 8 / 7 |
| Previous proposal, changed drives | 80 | 19 | 20 | 1 / 0 | 45 / 47 | 1 / 3 |

The **maximum step alone** produced 21 repeat returns with a cold
inverse in the wrist controls. Frozen and fresh table inverses and
broken command association each gave 35. Reset and passive gave zero.
That makes an imposed first lift a poor way to demonstrate learning.
The 15-count and maximum variants tied on repeat and triple totals
in both fitted panels. Frozen matched the fitted learner there.

On the final 176 draws, the previous-proposal rule gained three repeats
and lost none versus Ready. Two came from the same drive group. First
two drops per group improved from 21 to 22. Changed-grip repeats stayed
at 25. Settled returns stayed at 158. Frozen got 58 repeats, cold got
two, strictly preserving the first direction got 57 and forcing the
fitted minimum regardless of direction got 61. The last comparison
shows the cost of requiring support from the learner. The one-repeat
margin over freezing is too small to establish continual transfer.

In the last wrist panel, seven draws lacked an activation or impact
and 31 of the remaining 89 had no time for the command queue before
first impact. On the other 58, Ready had two whose targets did not
cross simulated wrist slack in time. The previous-proposal rule had
one. Earlier camera evidence or less delay remains a separate problem.
The test contains drops, so it cannot establish the effect of stronger
opening motion on [false releases](../desk53/README.md).

## Reproduction

Example using the local recordings from the repository root in PowerShell

```powershell
$env:MUJOCO_GL = 'glfw'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.venv\Scripts\python -m scripts.bouncing.advance_fit runs/ready/drops
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
.venv\Scripts\python -m scripts.bouncing.advance_score --study predict20 --first 236500 --count 6 --background $room --out runs/desk/D55predict20236500.json
.venv\Scripts\python -m scripts.bouncing.advance_audit @((Get-ChildItem runs/desk/D55predict*.json).FullName)
```

Use the zero-based room index, study, count and first seed in each
manifest row. Add `--transfer` where marked True. Audit one study
family at a time. Clocks, raw camera stills, logs and full simulator
records remain local.

In scores, `prior` is Ready and `relative` is the candidate in each
row above. The first two studies use the weighted estimate for
`relative`. `adaptive` repeats that baseline. `upward` preserves
direction. `blind` removes the previous-proposal requirement.
`requested` and `discounted` count nonzero interventions before final
clipping. `wrist_seen` counts a 0.2° upward readout by first hit.
The [audit](../../../scripts/bouncing/advance_audit.py) partitions
wrist draws using rounded milliseconds into missing, late, short of
slack, first motion down or first motion up. This is an opportunity
to move, separate from measured travel. `without_best` removes the
single most favorable drive group in one panel from the paired net.
Changes compare the primary candidate with Ready. First commands are
in encoder counts and previous lift is in radians.
