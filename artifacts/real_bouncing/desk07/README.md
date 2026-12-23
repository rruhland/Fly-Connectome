# Desk 07 · Recovering the drop pose under load

**Ready now limits the backswing past home to 0.6° per pitch joint.**
The motor can still request the full upward stroke. This applies only in
the desk pose where increasing shoulder lift, elbow and wrist flex angles
all lower the paddle in the local kinematic model. The [adjustment](../../../scripts/continual/bounce_lift_range.py)
can shorten a lowering request. It cannot reverse a proposal or add movement.
Keep the [Desk 06](../desk06/README.md) response blend, online inverse,
return controller, output setting, acceleration and speed. The new profile
is pitch2. Replay also recognizes pitch1 and earlier desk logs.

## Why test lifting and lowering separately?

Two older numeric records from the same pose show asymmetric behavior.
In a 334 ms window a 7.03° elbow request toward lift produced no resolved
elbow travel. Wrist flex moved 2.29° including terminal feedback. The
first confirmed 0.25° of wrist response took 133 ms. A 101 ms window
in the opposite direction showed 1.14° of elbow motion by the final
sample. These short records cannot identify load, saturation or delay
independently. The shoulder's small lift request also limits inference.

The earlier slow drive stalls both directions. In the new wrist scenario
the elbow can lower at up to 31°/s but cannot lift. Replaying the issued
deltas from loaded equilibrium, including the terminal sample, reduced
elbow mean absolute error on the short lowering trace from 0.41° to
0.29°. It increased error from 0° to 0.43° on another record with smaller
commands. Treat the four directional drives and four new combinations
as stress tests. A physical arm could differ from all of them.

### Is there enough speed?

At a modeled peak lift of 46 mm/s averaged over two sample intervals,
the strongest recorded wrist response is well below what sustained
vertical returns need in the simulator. This measures a particular
movement. It puts no upper bound on the real arm.

| Desired rise | Favorable ball | Intermediate | High loss |
|---|---:|---:|---:|
| 45 mm | 72 mm/s | 137 mm/s | 231 mm/s |
| 160 mm | 143 mm/s | 269 mm/s | 452 mm/s |

The [calculation](../../../scripts/bouncing/load_score.py) assumes a
centered vertical impact at the same height each time, gravity 9.81 m/s²
and the continuous limit of the bench's quadratic drag. Restitution and
drag pairs are (0.86, 0.07), (0.75, 0.11) and (0.61, 0.16). The upward
surface speed must equal (launch speed − restitution × arrival speed)
divided by (1 + restitution). The first drop can rebound passively from
stored energy. Sustaining the height is harder. Real restitution, actual
instantaneous contact speed and grip compliance have not been measured.

## Matched tests

```powershell
python -m scripts.bouncing.load_score --out runs/desk/desk07.json
python -m scripts.bouncing.load_score --start 96100 --transfer --out runs/desk/desk07_grip.json
```

Run with the local environment and in-memory Sandbox fixture. Each
panel uses 12 drives with eight seeded drops each. The first four have
direction-dependent speed and acceleration. The remainder cover the
symmetric profiles from Desk 06. The second panel changes drive settings,
grip and leverage. Each policy sees delayed marks and encoder feedback.
The evaluator alone sees impacts and true position. At the end of play
the ball leaves the image, optical processing continues until expiry,
and the fixture holds measured positions. The test assumes instant
braking at hold. Return uses the same 30 Hz exchanges and Return class
as Ready, with a two-second budget, five consecutive readings near home
and the correct target. A success also requires the simulated arm to be
within 1.5° of home on every policy axis after another 300 ms. Return
exchanges never train the motor. Each seed starts from a fresh pose even
after failure, retaining the appropriate controller memory. This is
neither a continuous hardware session nor a raw camera test.

All policies detected 187/192 drops with zero premature triggers.
A repeat means two or more active, upward contacts above 10 mm/s with
rises of at least 45 mm, possibly separated by other hits. Band counts
individual rises of 120–200 mm including passive ones. Returned counts
successful returns among the 187 triggered trials.

| Policy | Band | Assisted band | Repeat | Returned | Repeat and return |
|---|---:|---:|---:|---:|---:|
| Hold | 45 | 0 | 0 | 187 | 0 |
| CL694 reset | 29 | 5 | 2 | 158 | 2 |
| Prior Ready | 96 | 75 | 39 | 162 | 36 |
| Fixed backswing, carried inverse | 99 | 79 | 42 | 187 | 42 |
| Learned backswing, carried inverse | 96 | 76 | 38 | 187 | 38 |
| Fixed, fresh inverse each drop | 99 | 78 | 39 | 187 | 39 |
| Fixed, frozen table motor | 99 | 78 | 39 | 187 | 39 |
| Fixed, cold motor | 41 | 0 | 0 | 187 | 0 |

The learned alternative allowed follow-through proportional to a
confirmed lift above the loaded pose. Both alternatives recovered on
all 62 detected directional trials, up from 37. On the first panel the
fixed version completed 23 repeats with return versus 19 previously.
On changed drives it completed 19 versus 17. It gained ten and displaced
four across both panels. Median successful return time went from 500
to 467 ms. On the first two drops after a profile change it achieved
10 repeats with return versus 7 previously and 12 frozen. Over all drops
it gained 16 and displaced 13 against frozen. A general motor learning
advantage remains uncertain. The 0.6° choice is empirical and both
panels informed selection.

A separate 96-drop simulation on seeds 96200–96295, initialized with
a private copy of the earlier 2,635-update motor checkpoint, yielded
30 repeats with return versus 22 previously and 28 with learned range.
No physical recordings or learner state were overwritten or committed.

Earlier timing experiments also showed the risk of simply advancing all
strokes. Five extra ticks of lead improved repeats from one to three on
ten slow examples and reduced them from eight to two on ten uneven-drive
examples. Timing stays unchanged. The directional wrist scenario still
had **zero repeats in eight drops**. Returning reliably does not supply
missing lift. The next question is how much upward motion the other
joints can contribute under load and how early it can be commanded.
