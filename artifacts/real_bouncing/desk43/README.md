# Desk 43 · Keeping the next landing on the paddle

**Offline only. Ready stays at Desk 41.** Delaying part of the opening
lift and adding the [Desk 42](../desk42/README.md) short-flight response
raised repeat returns from 119 to 145 in 472 fresh simulated attempts.
Three-hit returns fell from 30 to 26. The same proposal with a frozen
table inverse also got 145 repeats. None of the 40 low-rebound trials
using the old wrist fits achieved a repeat. No change to live motor
commands, power, calibration, logging, checkpoints or arming.

## Which way does the ball escape?

The [diagnostic](../../../scripts/bouncing/lane_score.py) projects each
simulated contact or miss into two horizontal directions defined at the
drop pose. The first follows the change in face normal due to pitch.
The second follows base swivel. Neither direction, the true pose,
nor contact events are supplied to the controller. Distances at a
miss use the first simulated crossing outside the 76 mm disk.

On the first 72 mixed-drive transfer attempts, Ready had 55 second
hits reaching 45 mm. Of the following crossings, 31 were misses.
For 20 of those the larger error lay along the pitch direction.
Median absolute speed in that direction immediately after the first
hit was 131 mm/s for the misses and 48 mm/s for the 24 that landed.
This comparison is conditional on earlier hits. It motivated changing
the first stroke but does not isolate the effect of tilt.

## Timing from prior joint feedback

We compared four opening or recovery changes in development.
All use the same learner, shutter schedule and fake bus per draw.
Each policy has its own evolving history. Except for prior, each also
uses Desk 42's experimental second lift.

* **202000, 216 attempts.** Moving farther back toward the starting
  pose between lifts achieved 66–68 repeats against 67 with Desk 42.
  Holding roll unchanged gave 67, holding pan gave 69.
* **202200, 216 attempts.** Limiting each pitch axis to 0.45°, 1° and
  1.6° from home on the first three exchanges reduced median second
  crossing error on the mixed drives from 44.1 to 38.1 mm. It cost
  eight of 21 wrist repeats. Overall repeats fell from 74 to 62.
* **202400, 216 attempts.** Starting with wrist flex alone at 1.6 times
  the proposed lift, still clipped, kept 80 repeats and raised three-hit
  returns from 16 to 20. It displaced five prior Ready successes.
* **202600, 220 attempts.** Deferring some of the proximal lift using
  the response bank gave 88 repeats versus 82 with Desk 42 and 71 with
  Ready. Rotating the learned joint preferences gave 89. Deferring all
  or half gave 86 and 83. Dropping the delayed portion entirely gave 77.

The [selected rule](../../../scripts/continual/bounce_recenter.py)
estimates shoulder and elbow contributions to upward speed using
the first three 30 Hz intervals of the response bank's internal
1.5° step. At activation it averages the predictions under the
probabilities learned from previous encoder errors. At 36 mm/s
or less it leaves the original opening unchanged. At 108 mm/s or
more it defers both upward increments. Between these it linearly
interpolates the fraction. These are engineering choices. The virtual
step does not reach the bus.

The second exchange requests the deferred portion only if less than
60 ms has elapsed. Pan, wrist flex and roll retain their original
first increments. The controller still clips each combined request.
Only acknowledged motion enters the opening history. Ordinary local,
backswing, step and joint limits remain in force. The online update
uses no backpropagation.

## Fresh comparison

A repeat requires two or more active hits each above 10 mm/s upward
surface speed and reaching at least 45 mm, plus return to the starting
pose. Three-hit returns require three such contacts. They need not
be consecutive. Counts include failed acquisition and return.

| Simulated attempts | N | Ready | Desk 42 | Delayed opening only | Combined | Combined three-hit vs Ready |
|---|---:|---:|---:|---:|---:|---:|
| Mixed including changed camera, grip and physics | 216 | 84 | 91 | 88 | 92 | 14 vs 18 |
| Faster drives, low rebound | 176 | 18 | 29 | 17 | 36 | 3 vs 3 |
| Wrist fits, ordinary and low rebound | 80 | 17 | 17 | 17 | 17 | 9 vs 9 |
| All | 472 | 119 | 137 | 122 | 145 | 26 vs 30 |

* The combined rule gained 36 repeats and displaced 10 versus Ready.
  Dropping the best drive group leaves a net 23. Against Desk 42 it
  gained 19 and displaced 11. First-two-per-drive repeats rose from
  52 to 60 in 192, and changed-condition repeats from 36 to 42 in 136.
  All policies acquired 468 and triggered 425. Ready settled on 420,
  the combined rule on 419.
* The 256 rendered attempts improved from 71 to 86 with 15 gains and
  zero losses. Three-hit returns rose from 17 to 18. The 216 numeric
  attempts improved from 48 to 59 while three-hit returns fell from
  13 to 8. The same seeds recur across modeled drives. Consecutive
  attempts share learning, so these totals are descriptive.
* **Learning attribution remains weak.** Frozen CL694 got 145 repeats
  and 28 three-hit returns using the same timing rules. Clearing the
  inverse and response bank each drop while retaining pitch adaptation
  got 141 and 30. On numeric attempts alone the combined rule got 59,
  frozen and rotated inverse labels each got 61, a fixed response mixture
  got 58, rotated joint probabilities 62, cold 1, original table reset
  4 and hold 0.
* Across all second crossings, median distance from center moved from
  25.1 to 24.4 mm. Following second rises of 45 mm or more, misses
  increased from 69/199 to 104/235. In 85 of those 104 the larger
  error was along pitch. Increasing the count of two-hit attempts
  still leaves a substantial third landing problem.

## Does face angle matter independently of timing?

The [fixture experiment](../../../scripts/bouncing/fixture_score.py)
changes only simulated face geometry. It reuses 240 earlier draws,
including 48 wrist fits. The unmodified Ready and Desk 42 runs matched
their original hits, lane events, targets and returns exactly. All
fixture alternatives use Ready. Each still closes the loop on its own
camera marks and joint observations.

| Face model | Repeats | Three-hit returns | Edge misses |
|---|---:|---:|---:|
| Existing random mount and moving face | 101 | 19 | 155 |
| Add 1.5° to the modeled pitch parameter | 94 | 27 | 151 |
| Subtract 1.5° | 79 | 9 | 184 |
| Level start, retain joint-induced tilt | 103 | 35 | 119 |
| Random start, eliminate pitch and roll changes from lift and wrist | 102 | 28 | 136 |
| Level throughout | 109 | 59 | 16 |

The fixed-angle case retains rotation about the base axis. All cases
retain translation, latency, actuator limits, friction and spin. The
perfectly level face is an idealized intervention. It says nothing
about whether this arm can sustain that orientation while accelerating.
Even the wrist fits improved from three to eight three-hit returns
with an initially level face and to ten when level throughout. A
constant pitch bias displaced prior wins. This favors investigating
automatic pose estimation over prescribing a fixed angle.

## Can the camera see small changes in tilt?

The historical exposure renderer translates a fixed ellipse. It does
not render the change in the true contact normal. A [separate test](../../../scripts/bouncing/outline_audit.py)
projects the rim of a 152 mm circle with a pinhole camera, a moving
center, changing light and optionally an overlapping orange circle.

The [estimator](../../../scripts/continual/bounce_outline.py) corrects
the ellipse for perspective using its center, the image midpoint and
a 600 pixel focal-length prior. It removes the anisotropy due to
looking off-axis, then uses the projected axis ratio and minor-axis
direction to estimate a camera-relative normal. It assumes a circular
paddle facing the observer and pointing up in the image. It cannot
identify gravity or handle an unregistered camera change by itself.

We tested 200 new seeds at 0°, 2° and 5° change with and without
occlusion. We counted a success only if both centers were within
6 pixels and the angular change was within 1°. Missing outlines count
as failures. Each background has 1,200 pairs sharing the same 200
seeds. The synthetic focal length varied from 460 to 810 pixels.

| Measurement | Generated scene | Saved room background |
|---|---:|---:|
| Parallel projection | 558 | 415 |
| Approximate focal length | 1,092 | 756 |
| Exact simulated focal length | 1,113 | 775 |
| Match components with motion alone | 1,092 | 739 |
| Prefer original detections without motion | 1,092 | 778 |
| Prefer original detections plus motion | 1,092 | 841 |

A red shape near the bottom of the room image sometimes displaced
the moving outline. The last approach scores multiple candidates
using radius continuity and displacement in blade radii. It adds a
0.10 penalty for each departure from the original candidate. The
vertical feedback is a **synthetic proxy**, with 0.8–1.2 scale and
4 mm noise on the simulated lift. No real encoder alignment was
tested here. Nearest stationary matches can look deceptively precise.

The existing detector yielded usable normals on seven of eleven saved
table stills. The six similar views at sorted indices 3 through 8 had
a maximum pairwise angle of 1.10°. Their true angles are unknown.
The next experiment should test stable recovery of a gravity reference
from ordinary drops and camera motion, with no reference poses or
operator-entered angles. None of the new image estimates drive Ready.

## Reproduction

Use the local fake-bus environment with the [lane evaluator](../../../scripts/bouncing/lane_score.py)
and [score audit](../../../scripts/bouncing/lane_audit.py). Run each
unique study and first seed in [scores](scores.csv) and [fixtures](fixtures.csv)
using its per-drive count and transfer and reverse flags. Use
`--synthetic` when recorded is False. Otherwise clocks come from saved
camera traces. For rendered panels use the listed FPS and the tenth
sorted held still as background. Wrist-grid order stays fixed. Raw
captures, device traces and learner files stay local.

```powershell
python -m scripts.bouncing.lane_score check --first 202800 --count 6 --reverse --synthetic --out runs/desk/check43.json
python -m scripts.bouncing.fixture_score normal --first 202800 --count 6 --reverse --synthetic --out runs/desk/fixture43.json
python -m scripts.bouncing.lane_audit runs/desk/check43.json --out runs/desk/check43.csv
python -m scripts.bouncing.outline_audit --first 204500 --count 200 --held runs/visibility/held
```

Omit `--held` for the generated scene in [outline results](outlines.csv).
An initial 160 seeds beginning at 204300 informed component matching.
In motor scores, prior is Ready and boost is Desk 42. Relative denotes
each development proposal above and the combined rule from 202800.
Alone skips the short-flight boost. Tilt and exit medians are absolute
first-contact pitch-direction normal components times 1,000 and speed
in mm/s. Inner counts second landings within 40 mm. The fixture file
uses relative for added pitch and the same metric definitions.
