# Desk 48 · Can a visible rebound guide the next wrist angle?

**Keep wrist steering in shadow.** It reduced lateral speed and lateral
error in matched simulations. Most of the remaining error was along the
other axis. The number of repeat returns stayed flat. Ready now records
the first available estimate after hold. This work used local recordings
and simulated drives only. No physical bounces were verified.

## Correction to the response history

Ready has separate memories for the table-derived inverse, the early
pitch response weight and the measured lift dynamics. The inverse can
persist across sessions. The other two carry between attempts in the
same Ready session and start fresh on a new Ready press.

The pose and detector comparisons derived from the Desk 44
[pose evaluator](../../../scripts/bouncing/plumb_score.py) did not
call the outcome handler that saves the lift response bank. Desk 46
and 47 also overrode that handler. They retained the usual inverse and
pitch weight updates but started each response window without the prior.
This affects interpretation of the closed-loop motor results, including
fresh-memory controls. It does not change the standalone image checks.
The original studies remain available to reproduce their results.

The [new evaluator](../../../scripts/bouncing/sideways_score.py)
uses the existing response export after trials with feedback samples.
The legacy arm of the comparison skips that export. It matched every
original Desk 47 candidate target trace, release time, cue, impact
record and return status on [384 replayed attempts](replay.csv).
The other two roles used previous response estimates on 375 of those
attempts. All roles retained their own completed histories.

| Set of 192 | Selector | Response retained | Triggers | First contact up | Settled | Repeat | Three-hit |
|---|---|---|---:|---:|---:|---:|---:|
| Room 9 | Previous | Yes | 173 | 124 | 169 | 76 | 16 |
| Room 9 | Current | Yes | 176 | 128 | 172 | 78 | 16 |
| Room 9 | Current | No | 176 | 128 | 172 | 80 | 19 |
| Room 10 | Previous | Yes | 161 | 108 | 157 | 70 | 12 |
| Room 10 | Current | Yes | 165 | 113 | 161 | 73 | 12 |
| Room 10 | Current | No | 165 | 114 | 162 | 75 | 14 |

These reuse Desk 47's draws. Room 9 adds 0.2 ms of simulated processing
to all three roles. Room 10 adds none. The current selector gained six
repeats and lost one against the old one, leaving two net gains after
removing the strongest group. It improved the first two attempts per
group from 27 to 30 and the changed-grip subset from 80 to 81. Neither
selector improved three-hit returns over the other.

For the current selector alone, retaining the lift response lost four
repeat returns and five three-hit returns on these draws, with no gains.
Four three-hit losses were on the first two attempts per group.
The test carries memory across changes of simulated drives. A single
real arm can have more stable dynamics. [Desk 40](../desk40/README.md)
also found that resetting early pitch feedback harmed longer runs.
These are distinct memories. No live memory setting changed.

## Within-drop experiment

The [estimator](../../../scripts/continual/bounce_sideways.py)
uses the visible descent as a vertical reference and the detected
paddle span as a local scale. It estimates sideways speed on the
first visible rise. It fits a rotation between measured pitch and roll
changes and the movement of the visible paddle normal using the
[Desk 45 method](../desk45/README.md). No saved calibration, future
contact, world state, backpropagation or hidden camera transform enters
the proposed action.

Between 145 and 430 ms after release detection, try each new exposure
until a fit is available. The candidate extrapolates the initial offset
by 270 ms of observed transverse speed. It combines that speed with
2.5 times the extrapolated offset, divides by an assumed impulse per
unit mass of 2.3 m/s and takes the opposite sign. The rotation magnitude
is capped at 0.066 radians and projected onto wrist roll. These are
experimental scales, not measured contact physics. The synthetic policy
moves the roll target toward that offset through the usual incremental
limiter until 620 ms after activation. It still acknowledges the actual
issued targets to the inverse. The released Ready code never issues
this experimental adjustment.

The development set of 144 numeric attempts produced 75 repeats with
both Ready and roll steering, and 18 vs 23 three-hit returns. Moving
the base alone got 74 and 21. Pitch steering reduced these to 60 and
12. On another 192 numeric attempts, Ready got 90 and 36, roll 93 and
37, half roll 93 and 38, and repeated estimation 93 and 38. These runs
allow the history to diverge after any different action.

On 168 new numeric controls, Ready had 79 repeats and 17 three-hit
returns. Steering got 80 and 18. With steering, frozen inverse got
77 and 13, fresh memory 76 and 14, rotated labels 75 and 16, cold two
and zero, table reset five and two, and passive hold zero and zero.
Against frozen, the online version gained six repeats and lost three.
Against rotated labels it gained six and lost one. But on 192 new
rendered attempts, Ready and steering each got 74 and 22, versus 73
and 20 with steering and a frozen inverse. Two gains and two losses
against Ready canceled out. There is no replicated improvement in
repeat returns on rendered inputs.

## Isolating the effect on the current drop

Before each new attempt, we copied the baseline's inverse history,
pitch weight and response bank to all four roles. Only the baseline
contributed to the next draw. The [audit](../../../scripts/bouncing/sideways_audit.py)
checks identical incoming timing and evidence, matching post-hold
replays and no command difference before the first steering cue.
None of the 360 attempts diverged before first contact.

An early reverse-sign control used the reserved name `reverse`, which
also reverses an equilibrium correction. We excluded that role from
the independent-history results and reran the matched experiments with
`inverted` to change only the sign of the wrist target. Neutral moves
roll toward home at the same cue. Neither role represents passive hold.

| [Matched observation source](effects.csv) | Role | Speed after hit two, mm/s | Side error at third approach, mm | Other axis, mm | Repeat | Three-hit |
|---|---|---:|---:|---:|---:|---:|
| Numeric, 216 draws | Ready | 76.59 | 36.09 | 58.58 | 113 | 30 |
| | Roll | 67.19 | 31.58 | 58.46 | 113 | 31 |
| | Neutral | 74.77 | 36.08 | 58.56 | 112 | 30 |
| | Inverted | 95.74 | 42.31 | 58.33 | 113 | 28 |
| Rendered, 144 draws | Ready | 49.60 | 31.92 | 70.23 | 63 | 14 |
| | Roll | 43.73 | 27.89 | 69.72 | 63 | 13 |
| | Neutral | 50.27 | 32.07 | 70.36 | 63 | 14 |
| | Inverted | 78.16 | 39.93 | 69.88 | 62 | 12 |

All speed and error entries are mean absolute components in the
simulator's local roll and pitch directions. They are evaluation only.
The estimator produced cues on 149 numeric and 78 rendered attempts.
The second hit followed the cue in all four roles on 134 and 64
respectively. Of those, 134 and 62 had a third approach in every role,
including terminal edge misses. The third approach missed the paddle
on 54 vs 52 numeric and 25 vs 26 rendered attempts for Ready vs roll.
All return counts use the full denominator. A repeat requires at least
two active hits with paddle speed above 10 mm/s and rise at least
45 mm, then a settled return to home. Third hits use the same criteria.
Unassisted contacts may intervene.

The next useful test is to separate along-arm translation from face
rotation. Simply changing pitch cost upward contacts in development.
The camera measures only one transverse component, and a perfect
correction of that component can leave a miss in depth.

## Physical evidence and replay

The four earlier powered records have no paired outline history. In
three, each pitch axis traveled at most 0.36° peak to peak during
active feedback. In the fourth, wrist flex traveled 2.02° while the
shoulder and elbow showed no measurable travel. None can validate
the new cue. Ready records `summary.roll_comparison` only with outlines.
The replay advances by feedback sample time, uses only camera marks
already delivered and omits the current command's unacknowledged joint
sample. It returns null if evidence is insufficient. It does not write
motor targets or alter learning. All physical testing remains paused.

## Reproduce

Use the [panel list](scores.csv) with one run per study and first seed.
Use --reverse and --transfer where indicated. For a blank FPS use
--synthetic and no room. For rendered panels supply --fps and the
zero-based background index from the sorted local archive. For example

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[10].FullName
python -m scripts.bouncing.sideways_score fork --first 220200 --count 9 --reverse --synthetic --out runs/desk/example.json
python -m scripts.bouncing.sideways_score fork_view --first 220600 --count 6 --fps 20 --background $room --out runs/desk/view.json
python -m scripts.bouncing.sideways_audit runs/desk/view.json
python -m scripts.bouncing.unwind_audit runs/desk/example.json
```

For repeat and second, prior is the old rim detector with retained
response and relative is the current one. Elsewhere prior is current
Ready and relative adds roll. Early counts repeats in attempts one
and two per group. Changed counts repeats on transfer panels. Gains,
losses and without_best use prior in each file. The unscored sample
run used 218400, count 8, synthetic timings. Numeric marks omit actual
segmentation, and rendered marks reuse a room, simplified hands and
a synthetic wrist view. No runtime allowance was measured for steering.
