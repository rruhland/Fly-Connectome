# Desk 17 · Preserve the table lift while adapting to joint feedback

Ready now compares two inverse predictions on every active desk read.
The change targets the loss against frozen CL694 in [Desk 16](../desk16/README.md).
All experiments here ran offline. We have no verified repeated physical
bounces. The 20 and 30 FPS image tests tied the previous controller on
repeats. The clearest improvement came on simulated slow drives.

## Which signals can support the inverse?

[CL694](../../cl694_encounter_repeat/README.md) found that actions in
the six improved examples first differed after contact. [Desk 11](../desk11/README.md)
showed that many learned pairs need not change a single proposed movement.
The earlier physical traces include a large elbow command with no visible
elbow response. A slow wrist, a delayed drive and a stuck elbow each
make the requested position a poor proxy for actual movement.

In four archived practice records there were 50 active exchanges. Across
the three pitch axes we compared the starting command with each measured
endpoint up to 22 exchanges later. There were 1,527 overlapping intervals.
Only 191 showed over 0.13° motion and 41 both moved that far and agreed
with the starting command sign. Intervening commands can change the
endpoint. These counts describe the available feedback, not causal
pairs or independent observations. All four original records replayed
unchanged across 251 total exchanges.

### Two unsuccessful approaches

* We used [Desk 12](../desk12/README.md) response weights to estimate
  dead travel independently on each joint. A bounded directional offset
  could be spent once per reversal. Only the issued portion counted.
  On 96 general draws, repeats with recovery fell from 27 to 24, tying a
  fixed correction. On 80 slow draws they rose from 15 to 18 versus 17
  fixed. Adding travel only for lift scored 29 and 16. We left this out
  of Ready.
* We restricted both inverse fitting and pre-update scoring to eligible
  intervals. Requiring measurable displacement gave 37 vs 36 repeats on
  120 general draws and 24 vs 24 on 96 slow draws. Requiring matching
  direction as well reduced these to 25 and four. Restricting training
  to actions over 0.13° scored 23 and three. In the latter slow condition
  63 trials lacked a timely lift above dead travel versus seven normally.
  Selecting only conspicuous movements biases the inverse. Ready keeps
  all valid acknowledged intervals, including holds.

## What changed in the learner?

[Contrast](../../../scripts/continual/bounce_clearance.py) evaluates
the table and online inverse at the same goal, velocity, time to arrival,
current reference and motion history. It preserves the original horizon
interpolation. The stored table coefficients cover even 60 Hz horizons.
The 30 Hz updates leave odd horizons unchanged. On each of the shoulder
lift, elbow and wrist flex axes, the learner uses whichever value requests
more lift or less lowering. This requires the existing check of the local
lift direction in the desk pose. The other axes retain their online
values. This comparison operates inside the player, before two-tick
combination, pitch shaping, bounds and servo rounding. An individual
target can still lower. There is no prescribed stroke or contact flag.

The same learned motor statistics load at Ready. Only actual acknowledged
targets enter subsequent fits. No new checkpoint format, calibration,
camera setting, motor limit or arming behavior is required. Desk records
use `lift_readout: contrast1` for exact replay. Older logs keep their
original interpretation. This change applies to desk PAN, including
fresh-start comparisons. Browser shadow and legacy calibrated practice
remain separate. No backpropagation or simulator state enters control.

### Screening and selection

We compared preferring lift on every pitch read with the opposite sign,
a split at four remaining table ticks, just the first four exchanges
and using the table alone for those four exchanges. These approaches
shared full feedback and online updates. Numbers count drops with at
least two active rises of 45 mm or more at upward surface speed above
10 mm/s, followed by settling within 1.5° of home.

| Development | General / 120 | Slow / 96 |
|---|---:|---:|
| Previous Ready | 37 | 24 |
| Frozen inverse | 38 | 24 |
| Prefer lift throughout | 41 | 31 |
| Prefer lowering | 34 | 19 |
| Prefer lift near arrival | 42 | 28 |
| Prefer lift away from arrival | 36 | 21 |
| Prefer lift only at opening | 39 | 24 |
| Table opening, then prefer lift | 42 | 34 |

Keeping the table opening deferred every observed target difference
against frozen until after the first hit in these development runs.
On the next 192 general and 144 slow draws it achieved 76 and 41
versus 78 and 41 for previous Ready. Preferring lift throughout scored
80 and 48. We took this last choice to fresh validation with the order
of the drive profiles reversed.

### Matched runs from the table prior

Each panel starts from the 22-stroke CL694 prior and runs through
regular or changed drives, with separate histories for each role.
The slow panels deliberately overrepresent weak and wrist-only lifts.
Changed profiles vary grip, limits, lag, noise and drive response.
No panel measures the real frequency of these conditions.

| Repeats with recovery | General / 192 | Slow / 144 | Reversed general / 192 | Reversed slow / 160 |
|---|---:|---:|---:|---:|
| Previous Ready | 78 | 41 | 76 | 51 |
| Prefer lift throughout | 80 | 48 | 76 | 52 |
| Frozen table inverse | 75 | 24 | 65 | 33 |
| Original CL694 reset | 4 | 1 | 5 | 0 |
| Cold or passive | 0 | 0 | 0 | 0 |
| Gains / losses vs previous Ready | 3 / 1 | 9 / 2 | 1 / 1 | 2 / 1 |

The first two columns informed selection. The fresh reversed panels
added only one net repeat vs previous Ready. On the first two attempts
per drive in those panels, both online versions scored 16/56 and frozen
scored 14/56. On the changed subset the new version scored 66 repeats
versus 65 previously. Rotating new action labels scored 74 and 42 in
the reversed panels. Restarting the learner every drop scored 65 and
33. The new version first differed from frozen before first contact
on 76 general and 139 slow draws and at or after contact on 56 and 16.
The remaining 65 had matching target traces. This is evidence for
carrying experience on these drives. It does not isolate correct joint
credit as the sole cause.

Across the four numeric panels combined, first upward hits rose from
418 to 432, assisted 12–20 cm rises from 258 to 265, and settled returns
from 649 to 650. Triple assisted rises stayed at 29. Edge endings
increased from 505 to 513. There were no premature triggers. The
registration and release logic did not change.

### Earlier failures, stored learning and rendered cameras

* On the original Desk 16 numeric seeds, all 480 previous Ready and
  frozen traces reproduced their issued targets, contacts, endings and
  return verdicts. Repeats increased from 78/240 to 86/240, with 11
  gains and three losses. Frozen scored 85. These are reused draws.
* On the same 336 selection draws starting from the local 2,635-pair
  checkpoint, repeats rose from 117 to 127. Settled returns stayed at
  316. The rotated-label control scored 49/144 on the slow subset vs
  48 for the new rule. Earlier physical memory can change a comparison.
  The original file was read only.
* In two rendered panels of 65 and 66 draws, the table view used the
  same private desk image with changing exposure, blur, clutter and
  frame losses. The wrist view used delayed projected marks. The
  height guide was followed with ±32.5 mm error when available. The
  second panel used the saved checkpoint and reversed profile order.
  Across both, the blade was acquired 121 times, 101 triggered, 63 hit
  moving up and 97 settled. Previous and new Ready each scored 30
  repeats with no exchanged wins. Frozen scored 29. Of 38 detected
  releases without an upward first hit, 29 were already late relative
  to the simulated drive queue. Actuator learning cannot recover a
  command that starts too late. Earlier camera evidence remains a
  priority alongside lateral control.

## Reproduction

Use the project Python and sibling Sandbox fixture. No hardware
connection is required. [The driver](../../../scripts/bouncing/clearance_score.py)
writes local simulation results. For each four-run row add 0, 100, 200,
300 to the first seed. Use `--transfer` on the second and fourth and
`--slow` on the third and fourth. Counts are per drive. Each numeric
run uses delayed marks. Rendered trials take `--fps` and optionally
`--background` for a held RGB pair. The desk runs used the tenth local
pair in filename order. Omission generates a synthetic scene.

| Study | First | General count | Slow count |
|---|---:|---:|---:|
| pilot | 113000 | 4 | 20 |
| credit | 113400 | 5 | 24 |
| contrast | 113800 | 5 | 24 |
| check | 114200 | 8 | 36 |
| validate | 115000 | 8 | 40 |

Use `repeat` with 111300 and 111500, count 10, transfer on the latter,
for Desk 16. With `--memory` pointing to the local profile's learner.npz
use `carry` for 114200 and 114300, and `repeat --slow` for 114400 and
114500, with the same counts and transfer flags as check. Use `short`
114600 at 20 FPS and 114700 at 30 FPS transfer, count five. Use
`render` 115400 at 30 FPS and 115500 at 20 FPS transfer with the
checkpoint, count six. In check, short and carry the adopted method
is `up` and the table-opening candidate is `relative`. In contrast,
validate, repeat and render the adopted method is `relative`.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m scripts.bouncing.clearance_score validate --first 115000 --count 8 --out runs/desk/validate115000.json
python -m scripts.bouncing.clearance_score validate --first 115300 --count 40 --slow --transfer --out runs/desk/validate115300.json
python -m pytest -q tests/test_bounce_clearance.py tests/test_bounce_desk.py
```

The `recorded(data)` helper accepts a decoded Ready drop. Private
images, recordings and motor checkpoints are excluded from Git.
