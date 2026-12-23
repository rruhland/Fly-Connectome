# Desk 46 · Did the ball leave the hand?

**Keep Ready's existing release rule.** Comparing streaks in both
cameras and checking whether fingers moved with the ball reduced false
starts in rendered challenges. It did not increase repeat returns on
fresh simulated attempts. Only a post-hold comparison goes into Ready.
No motor, live camera or checkpoint was used in this study.

## First contact and returns

We used the [Desk 45 aligned renderer](../desk45/README.md) with a
fixed drop pose, synthetic camera turns, altered grips, noisy and delayed
drives, load changes, shutter blur, a saved room background and recorded
camera schedules. All roles got the same public observations up to
differences in processing time, actions and their consequences. No
reference height, survey, simulator state or gradients enter the policy.
The base controller is Ready's CL694-derived PAN policy with its usual
online updates. No pose correction from the Desk 45 experiment runs here.

[Fresh matched results](scores.csv) cover the **same 192 attempts** in
each row, with 24 groups of eight. All acquired the paddle. The timing
stress adds 1 ms to table frame availability. It is a sensitivity test,
not a measurement of execution time.

| Rule | Extra delay | Triggers | First contact up | Settled | Repeat returns | Three-hit returns |
|---|---:|---:|---:|---:|---:|---:|
| Ready | 0 ms | 163 | 111 | 161 | 67 | 15 |
| Combined candidate | 0 ms | 164 | 113 | 162 | 66 | 16 |
| Ready | 1 ms | 163 | 111 | 160 | 64 | 12 |
| Combined candidate | 1 ms | 164 | 114 | 161 | 64 | 13 |
| Candidate with frozen inverse | 1 ms | 164 | 113 | 162 | 66 | 12 |

First contact up means paddle speed above 10 mm/s at the first impact.
An assisted hit also requires active control and at least 45 mm of rise.
Repeat and three-hit returns require two or three assisted hits and
a settled return to the drop pose. Passive contacts alone score zero.

* Without added delay the candidate displaced one repeat and gained none.
  Adding 1 ms to Ready alone gained one and lost four. At matched added
  delay the candidate changed no repeat outcomes. The candidate's seven
  new profile cues included one recovered trigger and six earlier starts
  with a median lead of 47 ms over ordinary Ready.
* All three additional upward first contacts in the delayed comparison
  came at 20 FPS (29 to 32 of 72). At 30 FPS both got 82 of 120.
  The two frame rates have different drives and scenarios.
* Immediately after the camera turn both rules triggered on 19 of 24
  attempts, with 13 upward first contacts. The same five misses persisted
  at both delays. Four were at 20 FPS. With the added delay 101 of 192
  candidate trials ended at the edge before a third hit. Earlier detection
  cannot by itself correct lateral escape.
* In the separate 45-attempt 20 FPS controls, the candidate had 21 upward
  first contacts, four repeats and one three-hit return. Frozen, rotated
  action labels and fresh memory matched those totals. Cold, table reset
  and passive hold each scored zero for those three measures. This small
  panel gives no evidence of a repeat advantage from online inverse updates.

## What to trust when a mark disappears

[Rejoin](../../../scripts/continual/bounce_rejoin.py) tests recovery
after a stable two-view hold. It accepts either a consistent pair after
a table gap or two distinct, rapidly descending wrist exposures while
the table mark remains missing. It never creates a synthetic table mark.
In the 192 Desk 45 development draws this recovered five triggers, two
upward first contacts and one repeat. The prior matched the archived
Desk 45 triggers, hit records and return outcomes.

[Numeric challenges](marks.csv) show why that rule stays offline.
With a forced gap it raised detection from 105 to 169 of 200 while
median trigger time among detections rose from 111 to 138 ms. During a
wrist-only displacement it raised false starts from zero to 88 of 200,
and during common drift from zero to 75. On the [archived tracks](../desk28/README.md)
both rules recognized the same two of six selected drop windows and
neither fired on the three carried-ball windows. Each was replayed on
32 timing schedules. Those are nine windows, not 288 independent trials.
These tracks lack the paired color exposures needed for the next test.

## Motion blur and hand motion

[Smear](../../../scripts/continual/bounce_smear.py) measures how much
the lower ball edge shifts and widens relative to the held pair. It
uses the registered table image and the actual wrist exposure. On the
same development draws, dual profiles alone advanced 34 starts by a
median 33 ms. Upward first contacts rose from 121 to 128, but repeat
returns fell from 93 to 92.

A second check searches for grayscale texture above and beside the ball.
The combined rule requires stationary or retreating texture and enough
widening in both views for an early cue. It can also reject an ordinary
start when the surrounding texture follows the mark.

[Rendered challenges](hands.csv) used 48 fresh seeds per case. Four
release conditions varied finger withdrawal. Nine non-release conditions
included holding, tremor, lowering, lurches and rapid braking. Paddle
acquisition succeeded on 188 of 192 releases and 423 of 432 negatives.
Counts include failed acquisitions. The room and hand cutouts recur
across draws. The wrist background is simplified and its exposure offset
ranges from −36 to +3 ms. This is a controlled stress test of the
detector with synthetic motion, not an estimate of real false-start rates.

| Rule | Detected releases / 192 | False starts / 432 |
|---|---:|---:|
| Ready | 168 | 42 |
| Table profile with wrist motion | 170 | 92 |
| Both profiles | 170 | 82 |
| Both with stationary or retreating support and width threshold | 170 | 43 |
| Reject attached motion only | 166 | 23 |
| Combined | 168 | 24 |

Combined gained two releases and lost two, advanced six existing
detections, prevented 19 false starts and introduced one. The remaining
false starts still matter. Moving a held ball quickly can resemble a drop.

## Next attended run

[ProfileComparison](../../../scripts/bouncing/profile_comparison.py)
keeps references to up to 18 native frame pairs and a snapshot of the
last such window during a lock. After the hold request, or at the end of
an idle wait, it replays the two rules on that prefix. It discards missing
table frames and comparisons that cannot reproduce Ready's release time
or idle status. Only numeric observations and cue labels enter the log.
The candidate cannot issue a command or update learning. A missing cue
means none by the end of the prefix. A positive lead measures exposure
time and does not establish an equivalent gain in motor response.

For the five first-drop misses, separate failures to reacquire a stable
pair from cases with a good hold followed by lost frames. For trials with
upward contact, compare outgoing lateral speed and visible paddle rotation
in the Desk 45 report before changing stroke speed.

## Reproduction

From the repository root with the local archived camera data and CL694
assets, run the following in PowerShell. Raw captures stay local.

```powershell
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.rejoin_audit --first 212000 --count 200 --out runs/desk/marks.csv
python -m scripts.bouncing.smear_audit --first 213000 --count 48 --hands runs/visibility/held --background $room --out runs/desk/hands.csv fall open follow alone hold tremor slow fast ease lurch plunge dash brake
python -m scripts.bouncing.rejoin_score verify --fps 20 --first 213400 --count 8 --background $room --out runs/desk/verify.json
python -m scripts.bouncing.unwind_audit runs/desk/verify.json
```

Each study, first seed, count and FPS in scores.csv specifies one
simulation run. Pass --reverse and --transfer when those columns are
true. The prior is Ready. Relative means both gap cues in pilot,
dual profiles in profile, the texture check in finger, unmodified
Ready plus 1 ms in matched, and the combined rule in equal, verify
and controls. Guard adds early cues only. Screen checks attached
motion only. Early counts repeats in the first two attempts per group.
Changed counts repeats on transfer panels. Gained and lost count paired
repeat outcomes against prior. Without_best drops the largest group
gain within that file. Switch refers to the sixth attempt. Controls
stop after five. Development hand panels used 32 seeds starting at
212400 before adding screen and check. Check is the combined rule.
