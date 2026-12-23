# Desk 12 · How much of the lift is still pending?

## Why test a forward model?

In the 24-exchange [archived practice](../desk11/README.md) the last
elbow target was 7.03° above the initial command. The reported elbow
angle had not changed. The wrist had moved 2.02° and the first measured
change occurred about 133 ms after activation. This could involve limited
actuation, clearance, loading or feedback. The trace alone cannot tell.
These experiments keep all original drive settings and never use devices.

The table study [CL694](../../cl694_encounter_repeat/README.md) found
the first command difference after initial contact in six wins.
[CL610](../../cl610_local_write/README.md) found that correcting
individual actions for predicted lag hurt performance. Here we test
whether the learner reverses a target before the joint has finished
lifting. All changes use public measurements and issued references.
There is no backpropagation, separate stroke trajectory or access to
simulation state from control.

## What does action credit do?

On independent simulated runs, replace just the labels in the pooled
inverse and competition for each new fit. Keep actual feedback,
references, movement history and the CL694 prior. Each control scores
its own label assignment. Zero penalizes a nonzero prediction. Reverse
negates the actual acknowledged increment. Delay uses the preceding
increment. Mean assigns the same signed mean over the five axes to
each joint. Rotate shifts the action assignment by one axis.

| Labels | General repeats with return / 96 | Slow repeats with return / 80 | Slow upward second contacts |
|---|---:|---:|---:|
| Correct | 26 | 14 | 38 |
| Rotate | 23 | 16 | 49 |
| Frozen | 21 | 8 | 36 |
| Zero | 24 | 21 | 60 |
| Reverse | 26 | 24 | 64 |
| Delay | 24 | 15 | 35 |
| Mean | 23 | 21 | 57 |

Reversing the labels helped slow drives on these draws but tied the
correct inverse on the broader set. On one wrist-only example, the
correct inverse changed the wrist target from 65 counts above home to
six below by 433 ms. The surface was descending at 54 mm/s at the second
hit. The zero control maintained the high target and hit at +55 mm/s.
This motivated testing reversals, without adopting any false labels.

## Predicting motion before changing control

[Travel](../../../scripts/continual/bounce_travel.py) starts at the
first active encoder sample on each drop. Each pitch axis independently
weights 60 possible responses. They combine speed, acceleration, lag and
dead travel. An exponentially discounted absolute error scores each
response against subsequent feedback. Predictions assume no further
target changes. The next fit always uses the issued target. Only
the scoring code sees future positions. It includes endpoints after
intervening commands. They test prediction on the observed policy,
without identifying the causal effect of changing a particular command.

We used unchanged Desk 11 trajectories on a new 96 general and 80 slow
drops. For each eligible sample, forecast travel in the next one or
three exchanges (about 33 and 100 ms). Average absolute errors over
the three axes, then within each drop, then over eligible drops. Early
means the first five active commands, late means the rest. Fixed keeps
uniform weights. Rotated applies another joint's weights. Stationary
predicts zero change. Velocity extends the last measured increment.

| 100 ms forecast in degrees | Drops | Windows | Learned | Fixed | Rotated | Stationary | Velocity |
|---|---:|---:|---:|---:|---:|---:|---:|
| General early | 90 | 429 | .366 | .426 | .395 | .531 | .546 |
| General late | 78 | 1,039 | .257 | .539 | .469 | .645 | .712 |
| Slow early | 80 | 400 | .330 | .394 | .372 | .310 | .316 |
| Slow late | 79 | 1,258 | .164 | .440 | .512 | .425 | .363 |
| Archived physical, all | 3 | 38 | .093 | .146 | .154 | .086 | .043 |

The late advantage survived removing the single best drop against each
alternative in both simulated sets. Late 33 ms errors vs fixed were
.117° vs .215° general and .092° vs .172° slow. The very first prediction
is identical to fixed by construction. Three of four hardware logs had
an eligible 100 ms endpoint and most recorded movement was tiny. The
archive favors velocity. The learned model cannot be relied on for
physical motion just from these predictions.

## Development

From active command six, reduce only positive pitch increments when the
joint is behind its upward target. Measure displacement of the encoder
and target from their own values at activation, removing static sag.
Scale back lowering linearly for a gap from 0.3° to 1.1°. Leave every
other axis and all upward increments unchanged. No new command occurs
when the proposal is zero. The next fit sees only rounded, acknowledged
commands, including the effect of earlier reductions.

| Reversal handling | General / 96 | Slow / 80 |
|---|---:|---:|
| Desk 11 | 28 | 13 |
| Encoder gap | 30 | 19 |
| Gap after 100 ms forecast | 24 | 20 |
| Same with fixed weights | 29 | 17 |
| Same with rotated weights | 31 | 19 |
| Suppress all later lowering | 19 | 21 |
| Gap limited by weight predicting lift above 0.3° | 30 | 6 |
| Gap scaled by predicted upward travel up to 0.5° | 31 | 17 |
| Gap scaled by inferred speed | 28 | 17 |
| Gap scaled by inferred lag | 29 | 19 |

On fresh general and slow sets with twice as many drops per profile,
Desk 11 scored 57/192 and 48/160. Encoder gap scored 59 and 56, scaling
by predicted travel scored 61 and 55, and scaling by lag scored 58 and
57. Disallowing lowering for the first two commands gave 57 and 47 by
itself or 61 and 52 with the gap rule. We retained the simple gap as
the primary candidate and included travel scaling as a comparator.

## Motor history changed the outcome

Use fresh draws from the same drive families. All controllers had 189
detections in 192 general drops and 160 detections on slow drives. These
are separate runs from table memory and from the private checkpoint of
2,635 pairs. Individual histories span 12 profile groups for general
and two for slow. The second panel in each changes the grip and drive.

| Method | General repeats with return | Slow repeats with return | General up | Slow up |
|---|---:|---:|---:|---:|
| Desk 11 | 62 | 44 | 116 | 82 |
| Gap | 65 | 22 | 111 | 50 |
| Gap with rotated inverse labels | 68 | 49 | 117 | 79 |
| Gap with fresh inverse each drop | 72 | 42 | 115 | 73 |
| Gap with frozen table | 72 | 42 | 115 | 73 |
| Gap scaled by predicted lift | 70 | 43 | 113 | 74 |
| Same with misplaced response weights | 65 | 44 | 114 | 81 |
| Desk 11 private start | 62 | 44 | 116 | 82 |
| Gap private start | 66 | 26 | 110 | 54 |
| Gap scaled by predicted lift, private start | 69 | 46 | 113 | 78 |

Up counts first hits above 10 mm/s upward. On the slow tests, the
simple gap control lost 24 prior successes and gained two from table
memory. From private memory it lost 21 and gained three. The change
only touched commands six and later but the learned response to it
could alter the first command of subsequent attempts. In the private
start, the partial drive immediately following 40 wrist-only drops
had 20 upward first hits in 40 vs 37 previously. After 13 partial
drops, on the next attempt this controller initially requested two
counts down at both shoulder and wrist vs 20 counts up previously.

Scaling the gap reduction by predicted lift helped the general set
(+9/−1 from table, +8/−1 private). On slow drives the paired outcomes
were +4/−5 and +6/−4. This remains uncertain. We tested whether the
original CL694 readout can supply the opening while the inverse still
trains on every acknowledged pair, including the initial commands.

Holding the table readout for one, three or five commands gave
30/37, 31/40 and 30/43 general/slow repeats with return on a 96/160
subset and resampling of these seeds. Three commands with the simple
gap gave 31/41, the opening alone 28/37 and Desk 11 27/44.
None recovered the slow-drive score. Leave the original competition
active from the start of each drop.

## Separate confirmation

The candidate here scales the reduction by predicted lift as above.
Every variant except Desk 11, original reset and passive uses this
timing intervention. Misplaced rotates the response weights. Broken
rotates the inverse labels. New start resets the inverse on each drop.
Frozen holds the table inverse. Each controller sees the same sequence
of conditions. Results follow the [Desk 11 definitions](../desk11/README.md).
Repeat requires two active rises of at least 45 mm with upward surface
speed above 10 mm/s, followed by confirmed return within 1.5° after
settling. Changed counts repeats with return on the second panel alone.
Switch covers the first two attempts after a profile change.

| Controller | General / 192 | Changed | Switch / 44 | Slow / 160 | Changed | Switch / 4 |
|---|---:|---:|---:|---:|---:|---:|
| Desk 11 | 57 | 26 | 15 | 43 | 19 | 1 |
| Candidate | 60 | 30 | 16 | 37 | 8 | 2 |
| Misplaced | 54 | 26 | 15 | 46 | 19 | 2 |
| Broken | 66 | 31 | 19 | 51 | 20 | 2 |
| New start | 61 | 32 | 16 | 43 | 16 | 1 |
| Frozen | 61 | 32 | 16 | 44 | 16 | 1 |
| Cold | 1 | 0 | 0 | 0 | 0 | 0 |
| Original CL694 reset | 2 | 0 | 1 | 0 | 0 | 0 |
| Passive | 0 | 0 | 0 | 0 | 0 | 0 |
| Desk 11 private start | 55 | 26 | 15 | 42 | 19 | 1 |
| Candidate private start | 55 | 25 | 16 | 36 | 8 | 2 |

All saw 190 and 159 releases, none before release. The candidate gained
six general successes and lost three vs Desk 11 from the table start,
then gained eight and lost 14 in slow tests. The private comparison
gave +5/−5 and +8/−14. From table memory, general settled returns stayed
at 186 and slow returns went from 151 to 152. Assisted rises of 120–200 mm
fell from 73 to 72 and from 35 to 24. Neither forecasting improvement
nor the simulated second-hit gains establish a reliable control benefit.
**Keep the interventions offline.** Retain the existing Ready controller.

## Where the first hit was lost

The evaluator uses simulated drive delay and slack only after a trial.
For each missed upward first hit, compare the first active bus exchange
plus nominal drive delay to first contact. Where time remained, check
whether an upward target exceeded dead travel on any mobile pitch axis
before that cutoff. This approximate diagnostic uses times rounded to ms
and ignores acceleration and subsequent reversals. An early request alone
cannot ensure upward speed.

| First hit | Desk 11 general | Candidate general | Desk 11 slow | Candidate slow |
|---|---:|---:|---:|---:|
| Up | 111 | 103 | 73 | 53 |
| No release detected | 2 | 2 | 1 | 1 |
| Detection too late for drive delay | 57 | 57 | 42 | 42 |
| No timely lift above dead travel | 8 | 14 | 22 | 48 |
| Lift requested in time but missed | 14 | 16 | 22 | 16 |

Desk 11 recorded only eight upward first hits in 80 wrist-only drops.
Of the remaining 72, 30 were late, 22 lacked a timely lift request
and 20 had a timely request but insufficient speed. Next test earlier
detection against real archived pauses, hand-carried motion, motion
blur, occlusion and empty scenes. Also track the first issued target
after transfer. The current score can improve on later contacts while
hiding a poor opening.

## Reproduction

Use the project Python environment with the sibling Sandbox fake bus.
[The driver](../../../scripts/bouncing/travel_score.py) writes simulated
targets, per-profile results, paired gains and losses, and the initial
timing breakdown. The study name determines which candidate is called
`relative`. For each row run the four panels at offsets 0, 100, 200 and
300. Use `--transfer` on the second and fourth panels and `--slow` on
the last two. Counts are per profile.

| Study | First | General count | Slow count | Relative |
|---|---:|---:|---:|---|
| credit | 100000 | 4 | 20 | Correct inverse |
| predict | 100400 | 4 | 20 | Desk 11 |
| forecast | 100400 | 4 | 20 | Predicted gap |
| motion | 100400 | 4 | 20 | Weight predicting lift |
| gap | 100800 | 8 | 40 | Encoder gap |
| check | 101200 | 8 | 40 | Encoder gap |
| opening | 101200 | 4 | 40 | Three opening commands |
| confirm | 101600 | 8 | 40 | Gap scaled by predicted lift |

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m scripts.bouncing.travel_score --study confirm --first 101600 --count 8 --out runs/desk/confirm12_101600.json
python -m scripts.bouncing.travel_score --study confirm --first 101700 --count 8 --transfer --out runs/desk/confirm12_101700.json
python -m scripts.bouncing.travel_score --study confirm --first 101800 --count 40 --slow --out runs/desk/confirm12_101800.json
python -m scripts.bouncing.travel_score --study confirm --first 101900 --count 40 --slow --transfer --out runs/desk/confirm12_101900.json
```

For the private comparisons pass the saved memory to `evaluate` as
`initial` with the online roles only. The optional archive command
requires the local drop recordings. No recordings or checkpoints are
included here.

```powershell
python -m scripts.bouncing.travel_score --out runs/desk/recorded_travel.json --logs (Get-ChildItem runs/ready/drops/*.json).FullName
```
