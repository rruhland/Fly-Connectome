# Desk 10 · Where the first joint increment starts

**Decision.** Correct the initial motor reference in desk Ready. Keep
the existing optical timing, pitch adaptation, joint limits and physical
motor settings. The separate response-based timing shift stays offline.

## Observed mismatch

In the [table bus](../../../scripts/continual/drop_bus.py), a joint
increment is the difference between the table player's new reference
and its last internal target, divided by stride. The player starts at
the sensed pose. While discarding the startup quantization steps,
[Attempt](../../../scripts/bouncing/attempt.py) had replaced the last
internal target with the commanded physical hold position. Under load
these origins can differ by more than the intended movement.

For example, in simulated drop 97201 the first wrist target was 0.44°
down. Even forcing the player to use the current tick as its deadline
left that target 0.44° down despite an upward inverse proposal. During
the two stationary startup exchanges the internal target now takes the
player's own reference. Physical hold stays unchanged. This makes a
missing forecast yield a zero increment even when the arm sags. The
[issued-action learner](../../../scripts/continual/bounce_issued.py)
still sees actual encoder samples and acknowledged references. The
[earlier encoder translation](../desk08/README.md) remains off.

The four private pre-desk logs replayed all 251 exchanges under their
original controller. In a separate counterfactual on the two fast
recordings, feed their pre-action encoder and paired camera samples at
their original read times to a fresh table motor on the fake bus.
Stop at the first detected release. For the 24-exchange sequence the
old desk build requested +0.44°, +0.62°, +0.53° at shoulder, elbow and
wrist. The new one held all three pending a forecast. For the 51-exchange
sequence the request changed from 0°, +0.53°, −0.26° to −0.88° on all
three axes. Negative increments lift in this pose. The first recording
lacks usable blade marks. These are sensitivity checks with assumed
table blade centers and radii (438,400,96), (420,400,86) and (438,390,103)
in pixels. All three gave the same rounded results. There is no measured
arm response to these proposals.

## Acquisition and timing

The [study](../../../scripts/bouncing/stroke_score.py) runs CL694 through
the [loaded pose test](../desk08/README.md) with a finite blade, optical
dropout, camera delay, joint friction, limits, noise, changed grips and
the real return logic on the fake bus. Each role gets matched random
draws. Only public observations and command history enter the controller.
Each panel restarts from its specified initial memory. Online roles
retain motor fits across drops and profile switches. Pitch adaptation
remains active in matched frozen, cold and fresh controls.

The timing experiment shortens the horizon used by the inverse for the
first six active table ticks. It preserves actual optical deadlines and
never requests an action before release. Fixed uses up to 50 ms.
Adaptive reduces that advance to zero as the previous measured early
pitch travel increases from 0.65° to 1.45°. It starts at full advance.
Both keep the [Desk 01](../desk01/README.md) shift underneath.

Development used 96 drops, four per profile, with the [Desk 09](../desk09/README.md)
median processing budgets of 9 ms table and 1 ms wrist. Repeats with return
for table / private checkpoint starts were 12 / 11 previously, 24 / 27
with the origin correction alone, 11 / 13 with adaptive advance alone,
23 / 23 with origin and fixed advance and 25 / 24 with origin and adaptive
advance. The local checkpoint at 2,635 updates was read only.

## Confirmation

The practice loop takes a camera snapshot before the encoder transaction.
Median start-to-read times in the active parts of the four recordings
were 10.9, 10.1, 11.0 and 11.0 ms. For 192 fresh drops, allow a further
11 ms before marks become available to the simulated controller. This
approximates missed arrivals during readback. Keep camera timestamps and
drive delays unchanged. Use eight drops per profile across two 96-drop
panels. The second changes drives and grip geometry.

Up counts first hits with upward surface speed above 10 mm/s. Band counts
active hits above that speed with a 120–200 mm rise. Repeat requires
two active rises of at least 45 mm above that speed and a confirmed
return within 1.5° after settling. Switch is that same repeat criterion
on the first two drops after each profile change (44 drops). Changed
is the subset in the second panel. All detected 185 releases with zero
early triggers. The low return count of raw CL694 includes controller
return failures.

| Start and policy | Up | Band | Returns | Repeat | Changed | Switch |
|---|---:|---:|---:|---:|---:|---:|
| Passive | 0 | 0 | 180 | 0 | 0 | 0 |
| Original CL694 reset | 2 | 0 | 140 | 0 | 0 | 0 |
| Previous online | 77 | 58 | 180 | 28 | 12 | 3 |
| Corrected online | 106 | 71 | 181 | 41 | 19 | 8 |
| Corrected fresh per drop | 111 | 78 | 180 | 41 | 21 | 8 |
| Corrected frozen | 111 | 78 | 180 | 41 | 21 | 8 |
| Corrected cold | 1 | 0 | 180 | 0 | 0 | 0 |
| Corrected plus adaptive advance | 108 | 73 | 180 | 40 | 19 | 7 |
| Saved, previous | 78 | 59 | 180 | 31 | 13 | 6 |
| Saved, corrected | 106 | 72 | 181 | 39 | 17 | 7 |
| Saved, corrected plus adaptive advance | 107 | 73 | 181 | 40 | 18 | 8 |

The correction gained 22 repeats with return and displaced nine from
table memory. From the private start it gained 19 and displaced 11.
On the 101 trials with less than 20 encoder counts of available shoulder
lift, the corresponding totals were 17 to 18 and 18 to 16. With the
correction the online motor gained 11 and lost 11 against frozen. Only
one trial reached three assisted rises online, compared with three frozen.
The gains establish a benefit to fixing the reference in this simulation.
A continual motor advantage and reliable sustained bouncing remain open.

## Slower drives

We ran 40 new drops on each of two wrist-only and two partially mobile
profiles. All 160 triggered with no early releases. All roles returned on
151. Correcting the origin gained 23 repeat-and-return cases and lost two.
The wrist-only subset had just four upward first hits in 80 despite the
correction. An additional timing control allowed the corrected motor to
use frames that became available during the encoder read. That change
gained 16 and displaced seven repeat-and-return cases against the corrected
origin alone. It merits a separate check with the practice loop.

| Variant | Up | Repeat and return | Wrist-only up | Wrist-only repeat and return |
|---|---:|---:|---:|---:|
| Previous | 25 | 12 | 0 | 2 |
| Corrected | 69 | 33 | 4 | 6 |
| Corrected frozen | 69 | 33 | 4 | 6 |
| Corrected with adaptive advance | 71 | 30 | 9 | 7 |
| Corrected with newer frames | 82 | 42 | 11 | 8 |

## Reproduction

Use the sibling Sandbox fake bus and the project environment. Results
stay local. The private-start comparison uses the same panels with an
initial memory supplied to `evaluate`. No hardware or network access is
needed for the simulations.

```powershell
python -m scripts.bouncing.stroke_score --dev --method adaptive --read-ms 0 --count 4 --first 97600 --out runs/desk/offset97600.json
python -m scripts.bouncing.stroke_score --dev --method adaptive --read-ms 0 --count 4 --first 97700 --transfer --out runs/desk/offset97700.json
python -m scripts.bouncing.stroke_score --out runs/desk/stroke97800.json
python -m scripts.bouncing.stroke_score --first 97900 --transfer --out runs/desk/stroke97900.json
python -m scripts.bouncing.stroke_score --slow --count 40 --first 98000 --out runs/desk/joint98000.json
python -m scripts.bouncing.stroke_score --slow --count 40 --first 98100 --transfer --out runs/desk/joint98100.json
```

## Feedback timing

The encoder transaction often overlaps image processing. In the newer
snapshot experiment the desk takes the latest completed marks after
reading the joints. Reject any frame captured or processed after the
feedback timestamp. A changed scene during that read invalidates the old
cue and triggers reacquisition. The fake bus test checks a mark completed
6 ms into an 11 ms read, another completed at 14 ms, and camera changes
both while waiting and during play.

Both arms of the experiment use the corrected starting reference.
Use the original 9/1 ms processing model. Only the earlier snapshot pays
the additional 11 ms. Scores below use the same definitions as above.

| Matched cases | Up, earlier / newer | Band | Returns | Repeat | Switch |
|---|---:|---:|---:|---:|---:|
| 96 table start | 55 / 60 | 39 / 38 | 93 / 93 | 20 / 19 | 12 / 11 |
| 96 private start | 55 / 60 | 38 / 38 | 93 / 93 | 20 / 21 | 12 / 12 |
| 192 new, table start | 108 / 118 | 68 / 85 | 182 / 183 | 40 / 36 | 6 / 4 |

Table starts gained 22 repeat-and-return cases and displaced 27.
The changed panels declined from 32 to 24. Frozen scored 22 then 34 with
newer frames. On the first 96, fresh scored 22, cold, reset and passive
each zero. Those tests used four drops per profile at seeds 98200 and
98300, then eight at 98400 and 98500 for the online and frozen comparison.
The slow-profile result above did not generalize to all drives.

**Ready decision.** Refresh only when the existing early pitch response
weight is zero. Each Ready pose starts there. The most recent usable
[early travel](../desk06/README.md) of at most 0.65° also gives zero.
Keep the choice fixed within each attempt. The new summary field
`table_during_read` counts used table measurements that completed during
encoder transactions. Camera and encoder sample times stay unchanged.

On two new 96-drop panels, the conditional rule detected 188 releases
with no early triggers. From table memory it gained 13 repeats with
return and displaced seven. From the private checkpoint it gained ten
and displaced four. One fewer drop settled on return in both comparisons.
The conditional frozen motor still matched or exceeded online overall.
On the two wrist-only profiles, the conditional and earlier online snapshots
both gave three upward first hits and two repeats with return in 16 trials.

| Start | Up | Band | Returns | Repeat | Changed | Switch |
|---|---:|---:|---:|---:|---:|---:|
| Earlier, online | 105 | 68 | 183 | 41 | 20 | 8 |
| Conditional, online | 106 | 69 | 182 | 47 | 23 | 8 |
| Conditional, frozen | 111 | 74 | 182 | 48 | 28 | 11 |
| Earlier, saved | 105 | 68 | 183 | 41 | 20 | 8 |
| Conditional, saved | 104 | 69 | 182 | 47 | 24 | 9 |

These experiments compare access to simulated delayed marks. Desktop
timing, measured motor travel and repeated physical contacts still need
an attended trial. To repeat the timing panels, use the commands below.
The eight-drop runs include extra controls by default. They are independent
of the online and frozen arms used for the comparisons.

```powershell
python -m scripts.bouncing.stroke_score --refresh --first 98200 --count 4 --out runs/desk/snap98200.json
python -m scripts.bouncing.stroke_score --refresh --first 98300 --count 4 --transfer --out runs/desk/snap98300.json
python -m scripts.bouncing.stroke_score --refresh --first 98400 --out runs/desk/replicate98400.json
python -m scripts.bouncing.stroke_score --refresh --first 98500 --transfer --out runs/desk/replicate98500.json
python -m scripts.bouncing.stroke_score --conditional --first 98600 --out runs/desk/conditional98600.json
python -m scripts.bouncing.stroke_score --conditional --first 98700 --transfer --out runs/desk/conditional98700.json
```
