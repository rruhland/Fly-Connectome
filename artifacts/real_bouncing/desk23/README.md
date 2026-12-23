# Desk 23 · Keep the held ball in both cameras

Ready can move the blue preview ring down once if a steady ball is
visible in the table camera but never appears in the paired wrist
observations. This is a suggestion to the person holding the ball.
There are no changes to arming, release, motor timing, joint limits,
training or checkpoint contents. All tests were offline.

## Why change the guide?

In 108 rendered 20 FPS drops, Ready detected 77 releases. Nine failed
blade acquisition and 11 had no learned hold in the relevant window.
Ten of those 11 showed a table ball but no paired wrist mark during the
last 360 ms of waiting. At 30 FPS there were another five such cases
in 90 draws. A high release helps the slow drive, but the wrist camera
can lose the top of the trajectory.

The [preview adjustment](../../../scripts/continual/bounce_sightline.py)
uses the same registered table coordinates as the initial ring. It
runs while waiting. The first paired wrist detection or locked hold
disables further adjustments for that waiting window. After 270
idle exchanges Ready can start a new window with a new blade reference.
It also reacquires after return or a scene change.

* Require four table detections spanning at least 240 ms in the last
  360 ms. Reject stale marks, gaps over 140 ms, unsteady centers,
  implausible radii and observations far from the original ring.
* Keep the ring centered over the paddle. Suggest a position 2.75
  measured ball radii lower than the observed center. With a 40 mm
  ball this is approximately 55 mm. Leave at least 8.3 radii between
  suggested center and blade. Skip negligible shifts.
* Display the lower ring with a reminder to hold and wait. The
  registered camera marks and measured heights are untouched. Save
  the previous and new image coordinates with the local drop summary.

A missing wrist mark can also mean occlusion, low light or an
unrecognized color. The adjustment cannot fix all of those. The
current tracker still expects an orange ball and a visible red blade.

## Matched guide trials

The [evaluator](../../../scripts/bouncing/departure_score.py) runs
the [Desk 22](../desk22/README.md) controller with the same direct
joint outputs, response adaptation and return check. Each comparison
has independent motor memory. A repeat requires two active upward
contacts over 10 mm/s producing at least 45 mm of rise, then recovery
within 1.5° of home. Passive contacts alone never count.

First present the ball at the original ring with the existing ±32.5 mm
placement error. Only pre-release marks available by each host read
enter the guide. If it changes, replay that draw with the ball at the
suggested vertical position, keeping horizontal error, scene, clocks
and drive. The table camera projection is used only on the evaluator
side to simulate a new hold. This tests a person following the cue.
It does not estimate human compliance, reaction time or an actual
second exposure sequence. The partial placement control retains 65%
of the original vertical error on top of the new suggestion.

The shifted-view stress test moves visible wrist marks up 52 pixels
and discards those clipped at the top. Missing marks stay missing.
This approximates reduced field of view. It does not reproduce full
perspective or barrel distortion. The table uses rendered images on
a synthetic room scene with a screen, lighting changes and motion
blur. Wrist input uses synthetic projected marks with exposure blur.
The drive panels use archived camera clock spacings.

| Shifted wrist, 147 attempts | Triggered | Up first | Returned | Repeat and return | Three assisted |
|---|---:|---:|---:|---:|---:|
| Original ring | 75 | 43 | 73 | 22 | 2 |
| Conditional lower ring | 138 | 80 | 136 | 45 | 8 |
| Partial placement | 130 | 77 | 127 | 44 | 6 |
| Frozen inverse with guide | 138 | 78 | 136 | 45 | 8 |
| Fresh inverse and response per drop with guide | 138 | 78 | 136 | 43 | 8 |
| Always suggest 55 mm lower | 145 | 70 | 143 | 42 | 8 |

The guide changed on 68 attempts. Of these, one activated with the
original ring and 64 activated after repositioning. Overall the new
guide gained 26 repeats and displaced three. The net gain stayed 16
after removing the strongest drive group. On the first attempt per
drive the count rose from six to eight. Across the first two attempts
after switching drives it rose from 12 to 15. At 20 FPS repeats
went from 4 to 20 on 72 draws and at 30 FPS from 18 to 25 on 75.
Regular and transfer repeats combined across rates went from 9 and
13 to 16 and 29. Frozen matched the updating inverse. These gains
support visibility and placement. They cannot establish an advantage
for continual motor adaptation.

With the normal wrist view the ring moved once in 129 fresh rendered
draws, gaining one activation and one repeat (54 vs 53). In a second
20 FPS comparison using a saved room photograph, it moved twice in
72 attempts. Detections rose from 50 to 52 and repeats from six to
seven. Adding the wrist shift and irregular synthetic clocks to that
background yielded 40 vs 24 detections and five vs two repeats on
63 other draws. Always lowering achieved 48 detections and four
repeats there. The room photograph contains a partially visible
second paddle and orange ball. In some renders the two red regions
merge and bias the detected reference. Treat these as clutter tests.

## Earlier release experiments kept offline

[Departure](../../../scripts/continual/bounce_departure.py) tested a
second cue when the wrist camera was a few milliseconds behind the
table. It estimates how much of the table descent could already be
visible in that older frame. A separate fallback retains a recently
visible paddle through a blank blade detection if both cameras see
the ball descend. On 63 rendered 20 FPS draws this combination raised
upward first hits from 31 to 32 and tied at seven repeats. On 75
rendered 30 FPS draws it raised detections from 65 to 67 and repeats
from 29 to 30.

[Archived mark replay](../../../scripts/bouncing/departure_audit.py)
uses the same six earlier fall windows and three hand-carried windows
as Desk 18. The existing and experimental cues detected the same two
of six drops across all eight polling phases. Neither activated on
the three hand-carried windows. Some lost both views during descent.
Others lacked a sufficiently long initial hold.

In 520 additional slow lowerings at 90 mm/s, the original rule fired
four times. Requiring a distinct wrist observation and checking that
the wrist was previously quiet eliminated these four, but reduced
responsiveness on some actual falls. Worse, a 17 px simultaneous
image shift while the blade disappeared triggered the experimental
missing-face rule in 65 of 120 draws, even with the distinct-frame
check. Ready kept its existing rule, which stayed idle on those 120
draws. Avoid lowering the ball by hand after the green cue.

In a separate moving-hand check the wrist started blind and entered
view partway through a 55 mm reposition lasting 120–410 ms. The
existing rule stayed idle in 600 synthetic sequences. A fake Sandbox
test in [test_bounce_desk](../../../tests/test_bounce_desk.py)
follows the ring twice, confirms no motor writes before activation,
then checks return, replay and learner persistence. Neither exercise
can verify physical behavior.

## Reproduction

Use the project environment, single-threaded BLAS and local camera
clocks. Run each row twice, adding 100 to the seed and `--transfer`
on the second run. Counts are per drive. For photo rows pass the
tenth sorted held frame in `runs/visibility/held` via `--background`.
Private images, clocks and trial logs stay local.

| Study | First | Count | FPS | Background | Other |
|---|---:|---:|---:|---|---|
| trace | 127000 | 12 | 20 | photo | |
| trace | 127200 | 6 | 30 | photo | |
| pilot | 128600 | 7 | 20 | photo | |
| pilot | 128800 | 5 | 30 | photo | |
| guide | 130100 | 7 | 20 | photo | |
| guide | 130300 | 5 | 30 | photo | |
| shift | 130500 | 8 | 20 | synthetic | --reverse |
| confirm | 130700 | 8 | 20 | photo | --reverse |
| shift | 131500 | 5 | 30 | synthetic | |
| noise | 131700 | 7 | 20 | photo | --synthetic |
| repeat | 132000 | 6 | 20 | synthetic | |
| repeat | 132200 | 5 | 30 | synthetic | |

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_desk.py tests/test_bounce_sightline.py
python -m scripts.bouncing.departure_score shift --fps 20 --first 130500 --count 8 --reverse --out runs/desk/departure130500.json
python -m scripts.bouncing.departure_audit archive
python -m scripts.bouncing.departure_audit move lower cover fall --first 129500 --count 520
python -m scripts.bouncing.departure_audit both_move shake tremor pan wrist outlier empty hold arc --first 129500 --count 120
python -m scripts.bouncing.departure_audit adjust --first 130900 --count 600 --end 1.95
```

In trace there is only the current motor. In pilot, `relative` uses
the experimental paired cue with the recent-face fallback. In all
guide studies, `relative` uses the conditional ring, `prior` uses the
original ring and all roles use the ordinary release rule.
