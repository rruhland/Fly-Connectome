# Desk 35 · Recover some lift travel before the next hit

The [previous controller](../desk34/README.md) often kept raising the
paddle through the rebound. On its 456 numeric evaluation drops the
median face tilt went from 1.90° at first impact to 3.18° at second
and 5.35° at third. Only 35 of the 258 third contacts qualified as
assisted. The controls below test whether the learner can prepare
the next stroke while the ball is airborne.

## Controller

[Early](../../../scripts/continual/bounce_unwind.py) makes one estimate
at the first active exchange. The [approach model](../../../scripts/continual/bounce_fall.py)
compares the median earlier ball height with the latest optical height,
using a vertical release from rest. Subtract the frame age and
1.25 median camera periods, as in the [arrival diagnostic](../desk29/README.md).
If the estimated time to the initial paddle plane is outside the open
interval from 0 to 200 ms or unresolved, leave the previous controller
in place. A late camera or missing held samples can therefore disable
this change. All four old physical traces gave elapsed predictions,
so they supply no evidence for the new movement. No hardware was used.

On eligible drops, Ready starts a 100 ms interval 85 ms after the
release trigger. On each exchange it moves each proposed raised
pitch-axis target 85% of the way back toward its held reference.
Targets already on the lower side stay unchanged. This can reverse a
lift increment. The same step, local range, backswing, speed and joint
limits still apply. The correction is continuous in the proposed target.
There is no fixed joint pose sequence. The reference includes the
acknowledgement of the preceding rounded target, and the online inverse
learns from acknowledged changes and measured feedback as before.
Only the first crossing is used. A visible rise still enables Desk 34's
response-dependent split on later strokes.

This is a controller change with fixed parameters. It uses an optical
estimate of release timing. It does not identify actual impact, gravity
or the coefficient of restitution. Off-center hits, spin, camera latency,
a moving paddle or a ball thrown down can all invalidate the estimate.

## Selection

Each assisted hit requires an active controller, upward surface speed
over 10 mm/s and a subsequent rise of at least 45 mm. A repeat or triple
in the tables requires at least two or three such hits and a settled
return. Every attempted drop counts, including failures to acquire.
Impact labels belong only to the offline scorer. A ball can hit the
edge after a successful return flight.

* In 96 development drops, shrinking raised targets by 45% only on
  fresh visible upward marks reduced median third-contact tilt from
  5.22° to 4.09°. Repeats fell from 46 to 44 and triples from 4 to 2.
  Applying it only to the first visible rise scored 42 repeats.
* On the same 96 drops a 100 ms interval beginning at the predicted
  first crossing scored 46 repeats and 10 triples. Starting 33 ms
  earlier reduced first upward contacts from 62 to 57. Starting
  33 ms later gave 46 repeats and 12 triples. Increasing the fraction
  from 45% to 85% at the original crossing gave 47 and 11.
* The next selection panels compared those alternatives on new draws.
  We selected 85% for the next tests.

| Selection panel | Prior | 45% | 85% | 45% delayed 33 ms |
|---|---:|---:|---:|---:|
| Numeric, 192 | 98 / 16 | 105 / 19 | 107 / 25 | 101 / 18 |
| Rendered, 96 | 30 / 4 | 31 / 5 | 36 / 8 | 33 / 6 |

## Comparing optical timing with a fixed delay

Each cell gives repeats / triples with settled return. All policies use
the same initial scenes and simulated drives, with independent feedback
and subsequent learning. The frozen control keeps the table inverse
fixed while retaining the optically timed rule and body timing. Fresh
resets the inverse and response bank each drop, retaining the response
scalar. Fixed uses the same eligibility and unloading fraction, starting
85 ms after the release trigger on all eligible drops.

| Panel | Prior | Optical | Frozen | Fresh | Fixed |
|---|---:|---:|---:|---:|---:|
| Numeric, 216 | 101 / 12 | 102 / 22 | 99 / 24 | 100 / 27 | 105 / 22 |
| Rendered, 120 | 33 / 2 | 39 / 6 | 39 / 6 | 40 / 6 | 40 / 6 |
| Camera turn, 96 | 25 / 0 | 24 / 0 | 24 / 0 | — | — |
| Varied height and latency, 120 | 29 / 3 | 36 / 2 | 37 / 2 | 35 / 3 | 37 / 2 |
| Varied contact physics, 192 | 69 / 7 | 71 / 11 | 65 / 9 | 66 / 9 | 69 / 14 |

On the numeric 216, cold scored 1 / 0, passive hold 0 / 0, reset
4 / 1 and rotated inverse labels 105 / 21. The optical schedule
reduced median third-contact tilt on all five panels. It did not
reduce the pooled count of edge losses before the third contact,
305 versus 303. Changing the camera around first contact was
particularly difficult. The varied height and latency panel triggered
on only 24/45 drops at 20 Hz and 60/75 at 30 Hz. The different rates
represent different drives. They do not isolate a pure FPS effect.

**Decision.** On 648 draws with both options, fixed scored 251 / 44
against optical 248 / 41 and prior 232 / 24. Fixed gained 40 repeats
and displaced 21 against prior. Of these, 21 gains and 11 losses
diverged before the first contact. Against optical it gained 9 repeats
and lost 6, gained 5 triples and lost 2. First upward contacts were
375 fixed, 376 optical and 377 prior. In both new conditions 549
returns settled, identical to prior. The timing advantage is small.
We chose the fixed start for simplicity and performance across these
draws. The optical estimate gates the rule in both cases. A comparison
against an unconditional timer is still missing.

## Independent check after selection

Here the frozen and fresh controls use the selected fixed schedule.
The camera turns have a different local background and new seeds.
Early counts the first two drops of each drive. Changed uses unseen
drives, load, grip, travel and leverage changes.

| Policy | Numeric 168 | Camera turn 72 | Early repeats | Changed repeats | Assisted hits |
|---|---:|---:|---:|---:|---:|
| Desk 34 | 84 / 9 | 30 / 4 | 42 | 61 | 324 |
| Ready | 91 / 19 | 30 / 6 | 40 | 66 | 338 |
| Frozen inverse | 85 / 21 | 30 / 5 | 40 | 63 | 330 |
| Fresh fits | 85 / 20 | 30 / 6 | 40 | 63 | 332 |
| Optical start | 96 / 16 | 30 / 7 | 43 | 67 | 345 |

Ready gained 18 repeats and lost 11 against Desk 34. Of these,
11 gains and 8 losses first diverged before the first hit. It gained
13 triples and displaced one. Removing the largest positive
panel/drive group leaves a net gain of 4 repeats and 10 triples.
The first two drops per drive lost two repeats in total. Changed
profiles gained five repeats and eight triples. On the camera turns
alone it gained five repeats and lost five. The three-hit gain there
disappears when removing the strongest group.

Both controllers acquired 239 of 240, triggered on 225, had 158 first
upward contacts and returned to the drop pose on 220. Ready entered
the recovery interval on 218 attempts. Before the third contact
there were 99 edge losses versus 105. At third contact, median tilt
fell from 5.13° to 3.37° and radial miss distance from 42.3 mm to
38.9 mm. There were 74 contacts within 40 mm of center versus 67.
These medians condition on reaching third contact, 141 versus 135
attempts. The controller has no new lateral measurement. The evidence
does not establish reliable centering under arbitrary camera angles.

The optical schedule won more repeats on this check. The fixed schedule
won two more triples. The choice of schedule matters less consistently
than the recovery itself. The six extra repeats against the matched
frozen inverse came entirely from cases with first divergence before
first contact. Frozen scored one more triple. This does not replicate
the original table finding of improved follow-up play from within-drop
learning. Longer runs and the separation of persistent motor memory
from first-command effects need more work.

## Replay

Ready records `pitch_allocation` as `unload1`. The start in
`summary.unload_ms` is the scheduled offset, 85 ms or null. At an
exact 30 Hz, the first eligible command is at 100 ms. Recompute
eligibility from camera marks and use actual host times in replay.
The older `leverage1` and equal-split logs keep their own behavior.
The fake-bus two-drop test exercises the new and previous formats,
a second rise and an intentionally incorrect replay profile. One
simulated early stroke now travels 3.87° in aggregate by the response
reading. The earlier reversal avoids rejection for exceeding 5°
on the elbow. This changes the next drop's pitch weight from 0 to 1.
None of these simulated changes establish a physical rebound.

## Reproduce

Use `python -m scripts.bouncing.unwind_score STUDY --first SEED --count COUNT --out FILE`
from the repository root in the local Python environment. Each row
uses a separate output file per invocation. Run numeric once at the
listed seed and again with 100 added and `--transfer`. Rendered rows
use this pair with `--fps 20`, then another pair with `--fps 30`
starting 200 above the listed seed.

| Study | Seed | Count | Options | Background |
|---|---:|---:|---|---|
| pilot | 166000 | 4 | recorded | numeric |
| early | 166000 | 4 | recorded | numeric |
| confirm | 166200 | 8 | `--reverse` | numeric |
| confirm | 167000 | 4 | `--reverse` | 9 |
| check | 168000 | 9 | `--synthetic` | numeric |
| stress | 168400 | 5 | `--synthetic` | 10 |
| turn | 169000 | 4 | `--reverse` | 7 |
| varied | 169400 | 5 | recorded | 8 |
| physics | 170000 | 8 | `--reverse` | numeric |
| verify | 170200 | 7 | recorded | numeric |
| bump | 170500 | 3 | recorded | 6 |

The default uses recorded clocks. Backgrounds are local photographs
selected by zero-based name order in `runs/visibility/held/*.npy`
with `--background`. Omit that argument and use `--synthetic` for a
portable variant with different results. Run
`python -m scripts.bouncing.unwind_audit FILE ...` for common roles.
The pilot uses observed rises. In early and confirm, relative is the
45% estimate and fast the 85% estimate. In verify and bump, relative
is the selected fixed start and optical uses the estimated start.
On other panels relative is the 85% estimate. Prior always includes
the Desk 34 adaptive split. A live comparison still respects the
operator's Ready control.

The rendered panels use the previous image and motion pipeline,
including hand motion, image blur, exposure changes, timing and
registration. Turn and bump move the table camera projection starting
235 ms after release. Varied widens the guide error by up to 55 mm
either way and cycles camera delays through 12, 40 and 65 ms across
drives. Physics varies height from 135 to 292 mm, gravity from 7 to
13 m/s², restitution from 0.55 to 0.90 and friction from 0.05 to 0.40.
Only the evaluator sees these parameters. The simplified paddle model,
synthetic wrist projection and correlated attempts within a drive
limit generalization.
