# Desk 47 · Finding the correct paddle after a camera change

**Correction from [Desk 48](../desk48/README.md).** These original
simulations carried the inverse learner and pitch weight but omitted
the response bank used by Ready between drops. With that bank restored,
the matched comparisons below became 78 vs 76 and 73 vs 70 repeat
returns. The original runs remain reproducible as recorded.

**Ready now checks competing red contours.** When the largest
plausible red region poorly matches a paddle, another complete rim
can win. The new selector improved repeat returns in two fresh rendered
comparisons. The experimental search for a blurred ball remains offline.
There was no live camera, servo, checkpoint or motor setting change in
these experiments. Repeated physical contacts remain unverified.

## Why the five drops went missing

We traced all 192 verification draws from [Desk 46](../desk46/README.md)
with Ready's original release logic. Activation time, cue, hit records
and settled return matched every original trial. [Misses](misses.csv)
lists all 29 failures to start. Eighteen had acquired a stationary pair.
The records show table time in ms relative to simulated release and
x/y/radius in pixels. Wrist marks use the corresponding table times
for display. A question mark denotes an absent detection.

The sixth attempt follows a change in camera placement. Four of five
misses there were at 20 FPS with a hold. In room, a 9 px initial
descent was followed by a blank table frame. At 207 ms the mark was
15 px sideways from rest. In quick_dim, stalled and dim_load the
mark disappeared or jumped to a distant object during descent. Wrist
positions continued down. There was no evidence of a hold in the
fifth miss, weak at 30 FPS. The held ball was near x=338 and the
selected paddle near x=443, over 100 pixels apart.

The saved room photograph already includes another red object near
the bottom. In seven of the 120 development attempts at 30 FPS the
detector selected that region instead of the rendered paddle. A
larger region by area can have a shorter major axis than a wide,
foreshortened paddle. Those seven errors exceeded 130 px. Correcting
them recovered six triggers, including the weak camera switch, and
raised repeat returns from 55 to 59 on those 120 attempts. The setup
uses the visible guide, so a different paddle estimate can change the
simulated human release height as well as the controller's inputs.

## What changed in Ready

The [selector](../../../scripts/continual/bounce_contest.py) uses the
same red mask and existing ellipse eligibility tests. It keeps the
largest eligible contour if at least 48 of 64 radial checks find red
inside and background outside. It preserves existing successful
partial-rim rescues. When the original fit is weak and unrescued,
another whole contour must be over 12% wider with at least 57 of
64 checks passing. No absolute camera position or reference height
enters the selection. Historical studies still call the original fit.

[Image checks](images.csv) compare center and major radius together
by Euclidean error in pixels. With 200 overlays on each of 11 archived
table images, the number within 5 px rose from 1,560 to 1,575 of
2,200. All 15 gains came from images 9 and 10, indexed from zero.
Errors above 10 px fell from 437 to 422. On the 11 actual images
without overlays, both methods returned identical results, seven
detections and four abstentions. Correctness on those real images is
unknown. Timing columns are CPU wall times in ms under concurrent
simulation, unsuitable as camera latency measurements.

**Failure case.** An extra wide, clean red ellipse above an occluded
target can also be a decoy. That case lost one correct selection
(59 to 58 of 200) and increased errors over 10 px from 113 to 117.
Neither method identifies the arm by appearance. Keep the red blade
visible and check the cross before releasing the ball. The selector
leaves the existing release rule, arming, joint learning and recovery
controller intact.

## Matched closed-loop comparisons

[Scores](scores.csv) use the fixed drop pose, paired camera clocks,
aligned projection, synthetic changes of grip and viewpoint, varied
drive response, shutter blur and public inputs of Desk 46. The physical
model is for evaluation only. A repeat requires at least two active
hits with upward speed above 10 mm/s and rise of 45 mm or more, followed
by a settled return. Up counts first contacts above that speed. Each
set of 192 attempts has 24 groups of eight and includes 24 first
attempts after a change of view.

| Background and rule | Within 5 px | Over 10 px | Triggers | Up | Settled | Repeat | Three-hit returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9, original | 133 | 6 | 173 | 124 | 169 | 74 | 19 |
| 9, original +0.2 ms | 133 | 6 | 173 | 124 | 169 | 75 | 19 |
| 9, new +0.2 ms | 139 | 0 | 176 | 128 | 172 | 80 | 19 |
| 9, new +0.2 ms, frozen inverse | 139 | 0 | 176 | 126 | 172 | 78 | 20 |
| 10, original | 123 | 9 | 161 | 109 | 158 | 72 | 14 |
| 10, new | 131 | 1 | 165 | 114 | 162 | 75 | 14 |

The 0.2 ms delay is an imposed perturbation to table frame availability.
Comparing with the equally delayed original on background 9, the new
fit gained five repeats and lost none. Removing the largest group
gain left three. The first two attempts per group improved from 14
to 15 repeats and changed-grip attempts from 40 to 42. First
post-change triggers stayed at 22 of 24 and repeat returns rose from
six to eight. Background 10 gained three repeats and lost none, all
in one group. Early repeats rose from 14 to 16, changed-grip repeats
stayed at 41, and first post-change starts and repeat returns stayed
at 18 and nine. The backgrounds are related views from the same room.
Both were already used for the image checks. These are new draws, not
independent homes. Controllers retain histories, so differences
following a corrected trial can extend beyond that trial.

A further 120 draws with five attempts per group tested motor controls.
The original got 47 repeats, the delay-matched original and new fit
both 46. No competing contour changed their command histories. The
new fit got 43 repeats with frozen inverse, 43 with fresh memory, 45
with rotated update labels and zero each with cold, passive hold and
table reset. Against frozen, four gains and one loss left one net
gain without the strongest group. Against rotated labels, three gains
and two losses left none. This does not isolate a dependable benefit
of truthful online labels. The selector changes perception only.

## Release experiments kept offline

[Local color displacement](../../../scripts/continual/bounce_crescent.py)
registers a strip below the held ball, estimates ambient gain at the
sides, and measures pixels changing toward the held color. It requires
a separately timed wrist descent. In [masked challenges](hand.csv),
ordinary table marks were hidden from 45 ms onward while retaining
the images. Requiring stationary or retreating texture recovered
88 of 144 drops but added eight false starts to four in 324 hand
challenges. Relaxing texture evidence recovered 125 drops and added
59 false starts. With [wrist motion only](wrist.csv), none activated
on 64 draws. On the actual rendered 20 FPS development schedules the
strictly paired search gained no triggers in 72 attempts. Relaxing
texture checks gained four starts and one repeat with no additional
upward first contacts.

[Separate release controls](controls.csv) compare both paddle selectors
with the usual Ready trigger, using rendered table frames and synthetic
synchronous numerical wrist positions. Both saw 46 of 48 drops and
started on 43 of 48 rapid lowerings without a visible hand. Neither
started on empty, still, vanishing, shaking, slow lowering or tremor
trials. Fast lowering can still look like a release.

## Reproduction

Use the local CL694 artifacts and archived camera pairs. Raw images
and individual simulation histories remain local. Example commands
from the repository root in PowerShell follow.

```powershell
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.fall_score trace --first 213400 --count 8 --fps 20 --background $room --out runs/desk/trace.json
python -m scripts.bouncing.fall_score rank --first 215000 --count 8 --fps 20 --reverse --background $room --out runs/desk/rank.json
python -m scripts.bouncing.unwind_audit runs/desk/rank.json
python -m scripts.bouncing.contest_audit --first 216000 --count 200 --folder runs/visibility/held --out runs/desk/images.csv
python -m scripts.bouncing.rim_controls --contest --first 217600 --count 48 --background $room hold empty vanish shake lower tremor fast fall
python -m scripts.bouncing.smear_audit --local --mask --first 213000 --count 36 --hands runs/visibility/held --background $room --out runs/desk/hand.csv fall open alone follow hold tremor slow fast ease lurch dash plunge brake
```

For wrist only add --static, use case fall, first 218000 and count 64.
Trace uses 213400 through 213700 in steps of 100, 20 FPS on the first
two and 30 FPS on the others. Use trace_grip with --transfer on the
second and fourth. For the remaining panels use the study, first,
count, fps, background index, --transfer and --reverse from scores.csv.
Relative means the local gap rule for search, and the new selector
for contest, rank and rank_controls. Late means delayed original.
Gains and losses count paired repeats against the vs column.
Switch means attempt six. Error is measured at acquisition against
the simulated center and half-span, never sent to the learner.
