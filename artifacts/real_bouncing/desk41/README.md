# Desk 41 · Catch the rise before the next lift

**Offline only.** Ready can now recognize a rising ball directly from
recent table or wrist marks during its second lift window. In 480
matched simulations the new version gained 9 repeat returns and
displaced 4. Most of the net gain came from slow wrists. In the
low-rebound wrist panel **all 48 attempts failed** the repeat criterion.
The physical learner, servo settings and arming procedure were untouched.
Repeated real bounces remain unverified.

**Correction from [Desk 42](../desk42/README.md).** The short and
varied-physics fixtures originally bypassed parts of camera processing
after their initial exposure. We reran all six affected blocks with
both camera pipelines intact and updated the figures and CSV below.
The net repeat gain fell from six to five.

## Which change helped?

[Desk 40](../desk40/README.md) found that keeping the previous
attempt's pitch response helped longer runs. We first tried adjusting
that response during the current flight. The [experiment](../../../scripts/continual/bounce_gain.py)
estimated the median signed pitch rate over three encoder intervals.
After seeing the ball rise it raised the correction weight using
the strongest sustained response. On 120 simulated drops with
numeric camera marks, repeat returns fell from 74 to 66. Starting each
attempt from table memory gave 55 versus 49. Even a small increase
can disable [opening lift reuse](../desk38/README.md). This change
stays offline.

In several rendered runs the wrist stopped or reversed before the
second impact. The existing controller checked for a rise when the
table player updated its flight estimate. That can miss two good
image marks between updates. The [new cue](../../../scripts/continual/bounce_ascent.py)
checks marks at the time of the motor decision. It affects only
reuse of upward steps already acknowledged during this attempt.

* Use two marks from one camera, 15–105 ms apart, both dated since
  activation. Require the later observation to be at most 100 ms old.
  Search up to five recent entries, skipping missing marks. A repeated
  wrist frame cannot supply both observations. Check wrist processing
  time as well as capture time.
* Require radii between 9 and 55 pixels with ratio between 0.65 and
  1.55. Allow lateral movement below 1.75 mean radii. Require an upward
  displacement over 0.55 radii at less than 125 radii per second.
  Check the latest available pair in either stream and also the table
  pair available one exposure earlier.
* A positive cue can enable reuse for 150 ms within the original
  185–440 ms interval. The previous response gate, observed speed
  taper, recovery schedule, reference rounding and joint limits stay
  in effect. Ordinary visual tracking continues independently. The cue
  neither creates a ball position nor changes the player's clock.
  A camera jump, a lowering blade, clutter or hand motion could mimic
  a rise. This cue cannot establish contact.

Ready records `ascent1` and lists the additional proposed reuse times
in `summary.ascent_ms` before final limits. Replay reconstructs them
from dated marks and checks both command and timing history. The
four older physical attempts replayed with their original commands,
186 optical samples and final cumulative update count of 2,635.

## What the real observations changed

The most informative old desk recording had table centers at about
356, 324, 307 and 298 pixels vertically at 55, 86, 118 and 150 ms
after activation. At the 200 ms decision the newest step was only
nine pixels, below the rise threshold. The preceding step was about
17 pixels and the later of those marks was still only 82 ms old.
That pair passed. The original log lacks the new controller and the
independent wrist clock. This is an observation test only.

Allowing the preceding exposure changed four target traces across
240 comparison runs. Repeat outcomes were identical to the latest
pair alone. We kept the extra check because it covered that short
recorded rise within the same freshness limit. The held-out comparison
below used the complete rule.

## Evidence for the current controller

A repeat counts a drop with at least two active contacts, each with
upward paddle speed above 10 mm/s and subsequent ball rise of at least
45 mm, followed by a settled return. Intervening passive contacts are
allowed. All attempted drops count, including acquisition failures.

| Panel | Drops | Desk 40 repeats | New repeats | New 3-hit returns |
|---|---:|---:|---:|---:|
| Mixed numeric comparison | 144 | 66 | 66 | 8 |
| Rendered wrist | 48 | 12 | 17 | 1 |
| Rendered wrist with low rebound and changed grip | 48 | 0 | 0 | 0 |
| Fresh mixed numeric controls | 144 | 75 | 75 | 16 |
| Fresh rendered camera turns | 48 | 13 | 14 | 4 |
| Fresh rendered varied physics and changed grip | 48 | 12 | 11 | 1 |
| Total | 480 | 178 | 183 | 30 |

The final 240 draws alone gave 100 repeats on each side, two gains
and two displaced successes. They gave 21 versus 19 three-hit returns.
With the same cue, frozen CL694 achieved 98 repeats and returning to
the table inverse and clearing the response bank each drop gave 95. Across
the 144 numeric controls the online inverse scored 75 against 73
with rotated action labels, 73 frozen, 72 fresh, 1 cold, 4 original
table resets and 0 passive. These comparisons do not establish an
advantage from learning the correct joint associations.

Across all 480 draws, first-two-per-drive repeats went from 61 to 60
and transfer repeats stayed at 85. Both controllers acquired 477,
triggered on 436 and settled on 426. First upward contacts went from
275 to 279. A second-lift change can affect future first strokes through
each controller's separate history. On the 192 rendered draws, repeats
went from 37 to 42 and three-hit returns stayed at six. In 161 of
480 drops the new cue contributed at least one proposed lift. All 390
such exchanges followed first contact in simulation. This does not
guarantee correct timing with real frames.

**Low rebound exposes a speed limit worth investigating.** The wrist
alternatives from [Desk 38](../desk38/README.md) model 10.5–11°/s
and immobile shoulder lift and elbow. In the low-rebound stress panel,
restitution was 0.45–0.60. The paddle was rising faster than 10 mm/s
on 25 second contacts. Median rise after the second hit was 14.35 mm
and the maximum was 29.2 mm. In the ordinary wrist panel the median
was 58.7 mm. The draws and grip conditions also differ. The actual
coefficient of restitution and actuator limits remain unknown.

## Development and reproduction

[Aggregate scores](scores.csv) covers 1,448 paired draws. Development
used 240 pitch trials, then 176 cue comparisons including 64 reused
Desk 40 draws. Either view gave 81 repeats versus 66 previously.
Ignoring the rise test altogether gave 82. It lacks visual evidence
for initiating another lift. On the next 552 trials the latest-pair
rule gave 217 versus 203 repeats, including 114 versus 106 on rendered
images. Rendered three-hit returns stayed at 15. These development
results are separate from the 480 trials of the current rule.

Use the [evaluator](../../../scripts/bouncing/gain_score.py) with
the local project environment and Sandbox fake bus. Run once for each
first seed using the per-drive count in the CSV. Set `--transfer`
and `--reverse` as indicated. Use `--synthetic` for recorded equal
to zero. Otherwise the camera clocks come from local traces. For the
rendered rows pass the listed FPS and the tenth sorted local held
still as `--background`. The four wrist fits always use fixed order.
The mixed rows take numeric marks directly. Camera turns begin 235 ms
after release over 105 ms. The varied physics panel changes drop height,
gravity, restitution and friction. Simulator truth only enters scoring
and scene construction.

```powershell
python -m scripts.bouncing.gain_score verify --synthetic --first 199200 --count 6 --out runs/desk/gainverify199200.json
python -m scripts.bouncing.unwind_audit runs/desk/gainverify199200.json
```

The prior column uses Desk 40. Relative denotes the pitch experiment
for pilot and opening, latest-pair cue for seeds below 198600 in all
other studies and the current rule from 198600 onward. Latest retains
only the newest pair. Won and lost are paired repeat changes against
prior. Without best drops the largest drive-group net improvement in
each block. Supplement counts attempts with new cue times overlapping
proposed opening-step reuse. No raw images, motor records or learned
parameters are included here.
