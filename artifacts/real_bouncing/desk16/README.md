# Desk 16 · Can the first rise predict an edge miss?

Offline study following [Desk 15](../desk15/README.md). Ready keeps its
centered ring and direct CL694 control. No device was opened. Neither
the new prediction nor any simulator intervention drives the real arm.

## The recorded signal

Run `python -m scripts.bouncing.edge_review` to review the local numeric
Ready drops. The optional positional argument is another drop folder.
The [reviewer](../../../scripts/bouncing/edge_review.py) describes a
visible reversal in table pixels. With a desk1 reference it also reports
normalized motion and the earliest decision time relative to the release
trigger. Missing evidence stays null. It never loads a motor model.

One of four earlier orange-contact logs showed a large reversal. The
low point came 55 ms after the trigger. Over the following 160 ms the
detected ball rose by up to 57.5 px and moved 63.3 px right. The table
detector reported no blade in that interval. None of the four old logs
has the current reference radius. We cannot establish physical contact,
actuator contribution, true distance or a successful return from this.

## Where the ball leaves

The [experiment](../../../scripts/bouncing/edge_score.py) starts with
the Desk 15 policy, independent 20 or 30 Hz clocks, delayed 30 Hz fake
bus and a finite moving blade. Each comparison gets the same draw, its
own feedback, persistent motor history across profiles and the usual
return after optical loss. Numeric panels start from noisy detected
marks. Rendered panels include table exposure blur, occlusion, tone
changes, clutter and wrist mark blur. The simulated wrist is still a
projection. No test measures a real motor's available torque.

A repeat with return needs two active rises of at least 45 mm with
upward surface speed above 10 mm/s, followed by settling within 1.5°.
Third and fourth contacts include passive bounces. Edge endings may
happen after several good hits. In 96 numeric draws we changed one
physical assumption at a time, re-running the entire closed loop.

| Simulated intervention | Edge endings | Fourth contacts | Repeats with return |
|---|---:|---:|---:|
| Unchanged | 73 | 36 | 32 |
| Remove dynamic pitch from normal | 67 | 41 | 31 |
| Remove dynamic roll from normal | 73 | 36 | 32 |
| Zero initial grip angle error | 50 | 61 | 35 |
| Perfectly level throughout | 3 | 96 | 41 |
| Remove horizontal travel | 73 | 35 | 32 |
| Remove initial spin | 74 | 37 | 33 |

Grip angle matters in this model. A perfectly flat surface can preserve
many passive contacts while adding few assisted repeats. These changes
use hidden physics only on the evaluation side. In another 96 draws a
feedback correction to pitch after visible rise reduced median third
contact tilt from 3.4° to 2.9°. Repeats rose from 33 to 35, gaining eight
and displacing six, while edges rose from 73 to 77. Starting earlier,
using target tilt, only reducing lift and using a weaker correction
scored 37, 28, 31 and 36 repeats respectively. These exploratory motor
changes remain confined to the fake bus.

## How early can we see a problem?

The [estimator](../../../scripts/continual/bounce_drift.py) looks for a
descent and a low point near the held blade. On the first visible rise
80–160 ms later it projects the horizontal motion to 240 ms from that
low point using the slope of the two measured positions. It flags a
projected distance of at least half a blade radius from the starting
center. This is a fixed window in one view. It cannot see movement along
the optical axis. Only public marks and their timestamps enter the
estimate. The evaluator checks availability at the actual sample time,
including delivery and scheduling delays. A forecast after the second
crossing gets a separate late label.

| Online policy | Numeric draws | Edge before third | Rendered draws | Edge before third |
|---|---:|---:|---:|---:|
| Wide | 23 | 22 | 1 | 1 |
| Near | 185 | 74 | 23 | 9 |
| No estimate | 32 | 10 | 20 | 6 |
| Late | 0 | 0 | 0 | 0 |

The numeric warnings preceded the second contact or miss by a median
166 ms. Subtracting the modeled command queue left a median 122 ms
before allowing for acceleration, backlash or travel. One warning
would have missed even the queue deadline. Only 22 of 106 early edge
losses were flagged. On rendered inputs the single warning had 74 ms
left after the queue. Using a warning to stop an attempt would discard
potentially playable balls. The score is diagnostic only.

### Does online motor learning help on these draws?

All controls below use a centered start. The rendered trials follow
the Desk 15 height guide with ±32.5 mm error when acquired. The blade
was acquired in 41/44, release triggered in 36/44 and no early trigger
occurred. Numeric release detection was 234/240 with zero early triggers.
The forecast has no effect on any command.

| Controller | Numeric upward first / 240 | Numeric repeats | Rendered upward first / 44 | Rendered repeats |
|---|---:|---:|---:|---:|
| CL694 with online inverse | 146 | 78 | 19 | 9 |
| Frozen table inverse | 149 | 85 | 20 | 11 |
| Cold | 0 | 0 | 0 | 0 |
| Original CL694 reset | 18 | 1 | 1 | 1 |
| Hold | 0 | 0 | 0 | 0 |

The online controller settled 230/240 and 35/44 times. Relative to
frozen it gained five repeats and lost twelve on numeric draws. It
gained zero and lost two on rendered draws. The first two drops per
numeric drive scored 15/48 versus 16/48. On changed numeric profiles
it scored 44/120 versus 47/120. These results support transfer of the
table prior. They do not show an advantage from the current online
inverse update. The frozen comparator retains the shared optical and
pitch response adaptations.

## Would a shifted drop guide help?

The separate between-drop experiment measures displacement from the
median pre-release horizontal position to one or two visible positions
120–300 ms after reversal. It waits for two usable measurements in five
attempts, shrinks the median toward zero according to scatter, then
suggests the opposite displacement capped at 0.30 blade radii. A
missing ring cannot shift the start. We assume the user follows the
cue with the original lateral release noise. The model holds grip error
and viewing bearing for each drive block. Other variation, including
posture, image scale and release velocity, remains. Optical memory
resets at known block boundaries. In shuffle trials grip and bearing
change every attempt without a reset. This does not simulate or solve
arbitrary camera changes during flight.

| Repeats with return | Drops | Center | Adapt | Wrong sign | Last alone | Adapt gains / losses vs center |
|---|---:|---:|---:|---:|---:|---:|
| Numeric | 192 | 73 | 71 | 74 | 75 | 0 / 2 |
| Numeric shuffle | 144 | 53 | 53 | 54 | 54 | 0 / 0 |
| Desk rendering, initial | 65 | 13 | 17 | 9 | 16 | 4 / 0 |
| Desk rendering, fresh drives | 66 | 20 | 24 | 17 | 21 | 4 / 0 |
| Synthetic backgrounds | 40 | 18 | 17 | 17 | 20 | 1 / 2 |

All eight gains with the desk background were at 30 FPS. Both panels
reused a single private background. The 20 FPS groups had different
drives, so this cannot isolate frame rate. The guide stayed centered
in Ready because the benefit did not generalize. The sign control
uses the same encoder handling as the other roles. We discarded an
early comparison where the role name also switched encoder handling.

## Reproduction

Use the project environment and sibling Sandbox fake fixture. Each
invocation starts with the table prior. Counts below are per profile.
Use a separate output path per invocation. Omit the background option
for synthetic scenes. Desk renders use the tenth saved local RGB pair
in filename order, excluded from Git along with motor logs.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m scripts.bouncing.edge_score forecast --first 111300 --count 10 --out runs/desk/forecast111300.json
python -m scripts.bouncing.edge_score drift --first 112200 --count 5 --fps 30 --transfer --out runs/desk/scene112200.json
python -m pytest -q tests/test_bounce_drift.py
```

| Study | First seeds | Count | Input and options in order |
|---|---|---:|---|
| plant | 110000, 110100 | 4 | Numeric, transfer on second |
| drift | 110200, 110300 | 8 | Numeric, transfer on second |
| trim | 110400, 110500 | 4 | Numeric, transfer on second |
| shuffle | 110600, 110700 | 6 | Numeric, transfer on second |
| drift | 111000, 111100 | 5 | Desk 20, desk 30 transfer |
| forecast | 111300, 111500 | 10 | Numeric, transfer on second |
| forecast | 111700, 111800 | 4 | Desk 20 transfer, desk 30 |
| drift | 112000, 112100 | 6 | Desk 30, desk 20 transfer |
| drift | 112200 | 5 | Synthetic 30 transfer |

The next useful test is to estimate the missing direction from wrist
motion relative to the blade, measure prediction coverage under blur
and vary camera bearing independently. Any candidate must also beat
the frozen inverse on matched new drops without extra recovery losses.
