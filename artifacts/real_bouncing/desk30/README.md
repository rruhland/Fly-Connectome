# Desk 30 · Keeping a drop visible to both cameras

Ready now offers the lower dashed ring for the additional ball colors
recognized by [Desk 26](../desk26/README.md). It also explains when
a steady ball seen by both cameras is too low to acquire. No survey,
reference height or color selection is required. The cue is optional.
All testing used saved data, rendered imagery or a fake Sandbox bus.
Repeated physical bounces remain unverified.

## Why raising the ring failed

In [Desk 29](../desk29/README.md)'s rendered verification panel, the
15 attempts in the slow and two wrist-only drive groups all reached
a second physical contact in simulation. Three never activated. For ten
more the first target change above 0.15° plus the simulated actuator
delay reached or passed first impact. Of the other two, only one
produced upward speed above 10 mm/s at that impact. None scored a
repeat with recovery. There were also edge losses, but a second contact
alone did not fix the timing problem.

[Release height experiment](../../../scripts/bouncing/altitude_score.py)
on 96 new draws with the saved room background and orange ball.
These are initial ring suggestions before any visibility correction.
The same placement error is applied to each alternative. Scene scale,
blade fit and clipping affect the actual simulated clearance.

| Suggested clearance | Median simulated clearance | No wrist mark before release | Starts | Up first | Repeats with recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current 20 cm at 30 Hz, 23 cm at 20 Hz | 218 mm | 22 | 68 | 43 | 23 |
| 23 cm | 232 mm | 28 | 62 | 41 | 17 |
| 25 cm | 241.5 mm | 40 | 52 | 34 | 16 |
| 27 cm | 258 mm | 48 | 44 | 29 | 13 |

The wrist count includes failed blade acquisition. On the 12 slow
and wrist-only draws, 25 cm changed the number with late commands
from five to three while missed releases rose from two to five.
Keep the original initial height policy.

## Automatic feedback while waiting

[ColorGuide](../../../scripts/continual/bounce_color_guide.py) keeps
up to 16 recent registered table candidates separate from the paired
motor observations. Previously, the automatic color selector required
a match in both views before emitting a colored mark. This left the
preview unable to detect a green, white, blue or violet ball clipped
out of the wrist image. Orange had its own detector.

The preview now accepts a single round candidate near the ring, checks
for a completed wrist image, clears ambiguous or changing color histories
and stops looking for an unpaired color once a matching wrist candidate
has appeared. The [existing stability test](../desk23/README.md) still
requires at least four table observations spanning 240 ms. It can
move the suggestion lower only once in a waiting window. The new
path records `summary.guide_change.unpaired_color` when used. The
release detector, movement rules and learning inputs are unchanged.
The unpaired candidate cannot prime a hold or become a training label.

For a steady two-camera hold **below the acquisition height**, the UI
now suggests raising the ball to the ring. The test uses the same
5.5 apparent ball radii as the initial desk anchor. It requires both
cameras, checks the ring leaves enough room and stops giving this
advice after any lock. Repeating the 11 saved held image pairs as
stationary inputs produced seven valid blade references. Six pairs
showed a low ball and elicited the prompt at both 20 and 30 Hz.
The other lacked a table ball. These were repetitions of individual
frames, not independent observations of human motion.

## Closed-loop evidence

[Simulation](../../../scripts/bouncing/color_guide_score.py) renders
both cameras, with a 52 px shift narrowing the wrist view at the top.
The ball cycles through the four additional colors. Each draw first
presents the same held ball to both guidance rules. Use only marks
available before release. Replay the same draw at each suggested
position. A partial adjustment adds back 65% of the original signed
placement error. The simulated hand model assumes compliance. It does
not measure whether a person can follow the cue. A separate continuous
motion test below exercises the intervening movement.

Each controller carries independent learning state. A repeat requires
two or more active rises of at least 45 mm each with upward surface
speed above 10 mm/s and a settled return within 1.5°. Early counts
use the first two draws per drive. Changed drives include grip and
actuation changes. The camera turn begins 235 ms after release.

| Panel and policy | Starts | Up first | Settled | Repeats | Early | Changed drives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic room, 96, previous | 44 | 30 | 43 | 18 | 7 | 10 |
| New guide | 78 | 48 | 76 | 31 | 13 | 18 |
| Saved room, 96, previous | 34 | 26 | 34 | 17 | 8 | 11 |
| New guide | 63 | 39 | 63 | 23 | 11 | 15 |
| Partial adjustment | 59 | 39 | 59 | 25 | 11 | 16 |
| Frozen inverse | 63 | 39 | 63 | 23 | 11 | 15 |
| Cold inverse | 63 | 1 | 63 | 1 | 0 | 0 |
| CL694 reset | 63 | 2 | 45 | 0 | 0 | 0 |
| Passive | 63 | 0 | 62 | 0 | 0 | 0 |
| Camera turn and synthetic clocks, 72, previous | 38 | 23 | 37 | 17 | 12 | 10 |
| New guide | 60 | 34 | 59 | 23 | 15 | 15 |
| Partial adjustment | 57 | 33 | 56 | 22 | 14 | 13 |
| Frozen inverse | 60 | 34 | 59 | 22 | 14 | 14 |

Across these panels the new guide gained 14, seven and seven repeats
respectively and displaced one on each. Excluding each panel's largest
group gain left net gains of 11, four and four. There were no premature
triggers. The frozen comparisons show that the principal gain is
visibility. The slow and wrist-only drives still scored zero repeats
on the saved-room check. In 36 ordinary unshifted color trials, one
adjustment increased starts from 31 to 32 and repeats from 11 to 12.
In 36 shifted orange trials both versions adjusted 13 times, started
27 times and scored seven repeats.

[Rendered wrist-edge check](../../../scripts/bouncing/color_guide_audit.py)
moves the held ball over 120–480 ms after the lower ring appears.
The wrist sees a partially clipped disk entering from above. Both
views use shutter histories, brightness changes, pixel noise and
independent phase. These tests isolate appearance and movement with a
fixed known blade reference. Across 64 draws each, wrist absent stayed
waiting 64 times, reposition then hold locked 64 times, and reposition
then drop detected all 64 falls. No premature starts. These tests do
not cover every possible hand motion, especially pausing and resuming
after the prompt has turned green.

The [Ready integration test](../../../tests/test_bounce_desk.py)
also exercises the low orange prompt, a clipped green hold followed
by white, no writes during positioning, replay of the resulting
attempts, return and checkpoint restoration.

## Reproduction

Use the repository environment. Recorded camera timings and the local
photo are private. For runs without them, omit the photo and add
`--synthetic`. Results will differ. For each four-part panel start at
20 Hz, add 100 to the seed for `--transfer`, then add 200 to both
starting seeds for 30 Hz. Use distinct output paths.

| Module in scripts.bouncing | Study | First seed | Count | Flags |
| --- | --- | ---: | ---: | --- |
| altitude_score | pilot | 152800 | 4 | `--reverse --background $photo` |
| color_guide_score | pilot | 153200 | 4 | |
| color_guide_score | check | 153600 | 4 | `--reverse --background $photo` |
| color_guide_score | confirm | 154500 | 3 | `--synthetic` |

The orange control uses only 154000 and 154200 with the saved photo
and reversed order. Normal uses only 154100 and 154300 with transfer.
Both use three draws per drive.

```powershell
$photo = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.color_guide_score check --first 153600 --fps 20 --count 4 --reverse --background $photo --out runs/desk/color_guidecheck153600.json
python -m scripts.bouncing.color_guide_audit absent --count 64
python -m scripts.bouncing.color_guide_audit hold --count 64
python -m scripts.bouncing.color_guide_audit drop --count 64
```
